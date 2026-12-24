// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <locale>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

#include "builder/api/metadata_store.hpp"
#include "builder/arch/mmproj_builder.hpp"
#include "builder/arch_registry.hpp"
#include "builder/gguf_builder_decoder.hpp"
#include "builder/projector_registry.hpp"
#include "cnpy.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "gguf_writer.hpp"
#include "gtest/gtest.h"
#include "model_adapter_attribute.hpp"
#include "model_contract.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/frontend/gguf/adapt_mmproj_to_genai.hpp"
#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/frontend/gguf/extension/projector.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "openvino/frontend/gguf/make_stateful.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/gelu.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/mvn.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/tensor_iterator.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/serialize.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"

namespace {
class CommaDecimalPoint : public std::numpunct<char> {
protected:
    char do_decimal_point() const override {
        return ',';
    }
};

class ScopedGlobalLocale {
public:
    explicit ScopedGlobalLocale(const std::locale& locale) : m_previous(std::locale::global(locale)) {}
    ~ScopedGlobalLocale() {
        std::locale::global(m_previous);
    }

private:
    std::locale m_previous;
};

class GGUFMMProj : public ::testing::Test {
protected:
    ov_gguf_test::GgufWriter writer;
    std::string path =
        (std::filesystem::temp_directory_path() / (ov::test::utils::generateTestFilePrefix() + ".gguf")).string();
    void SetUp() override {
        writer.kv_str("general.architecture", "clip");
        writer.kv_bool("clip.use_gelu", true);
    }
    void TearDown() override {
        std::filesystem::remove(path);
        std::filesystem::remove(path + ".baseline.gguf");
        std::filesystem::remove(path + ".xml");
        std::filesystem::remove(path + ".bin");
    }
    void weight(const std::string& name, const std::vector<uint64_t>& dims, bool norm = false) {
        writer.filled_tensor(name, dims, norm, 0.01f);
    }
    void encoder(const std::string& modality,
                 const std::string& projector,
                 uint64_t positions = 16,
                 bool legacy_ffn_names = false,
                 uint32_t ffn_width = 12,
                 bool zero_ffn_weights = false) {
        const auto meta = "clip." + modality + ".";
        const auto p = modality == "vision" ? std::string("v.") : std::string("a.");
        writer.kv_bool("clip.has_" + modality + "_encoder", true);
        writer.kv_str(meta + "projector_type", projector);
        writer.kv_u32(meta + "embedding_length", 8);
        writer.kv_u32(meta + "feed_forward_length", ffn_width);
        writer.kv_u32(meta + "block_count", 1);
        writer.kv_u32(meta + "projection_dim", 6);
        writer.kv_u32(meta + "attention.head_count", 2);
        writer.kv_f32(meta + "attention.layer_norm_epsilon", 1e-5f);
        weight(p + "position_embd.weight", {8, positions});
        for (const auto* n : {"ln1", "ln2"}) {
            weight(p + "blk.0." + n + ".weight", {8}, true);
            weight(p + "blk.0." + n + ".bias", {8});
        }
        for (const auto* n : {"attn_q", "attn_k", "attn_v", "attn_out"})
            weight(p + "blk.0." + n + ".weight", {8, 8});
        const auto up = p + "blk.0.ffn_" + (legacy_ffn_names ? "down" : "up") + ".weight";
        const auto down = p + "blk.0.ffn_" + (legacy_ffn_names ? "up" : "down") + ".weight";
        if (zero_ffn_weights) {
            writer.tensor(up, {8, ffn_width});
            writer.tensor(down, {ffn_width, 8});
        } else {
            weight(up, {8, ffn_width});
            weight(down, {ffn_width, 8});
        }
        if (modality == "vision") {
            writer.kv_u32(meta + "image_size", 8);
            writer.kv_u32(meta + "patch_size", 2);
            writer.kv_u32(meta + "projector.scale_factor", 2);
            weight("v.patch_embd.weight", {2, 2, 3, 8});
            weight("v.patch_embd.bias", {8});
            weight("mm.soft_emb_norm.weight", {8}, true);
            weight("mm.input_projection.weight", {6, 8});
        } else {
            writer.kv_u32(meta + "num_mel_bins", 4);
            weight("a.conv1d.1.weight", {3, 4, 8});
            weight("a.conv1d.2.weight", {3, 8, 8});
            weight("a.conv1d.1.bias", {1, 8});
            weight("a.conv1d.2.bias", {1, 8});
            weight("mm.a.fc.weight", {8, 6});
            weight("mm.a.fc.bias", {6});
        }
    }
    std::shared_ptr<ov::Model> convert(const std::string& suffix = {}) {
        const auto model_path = path + suffix;
        OPENVINO_ASSERT(writer.write(model_path), "Failed to write GGUF test model: ", model_path);
        ov::frontend::gguf::FrontEnd frontend;
        return frontend.convert(frontend.load(model_path));
    }
    void add_resampler_weights() {
        writer.kv_u32("clip.minicpmv_version", 3);
        writer.kv_u32("clip.minicpmv_query_num", 3);
        weight("resampler.query", {128, 3});
        weight("resampler.kv.weight", {8, 128});
        weight("resampler.proj.weight", {128, 128});
        for (const auto* name : {"q", "k", "v", "out"}) {
            weight(std::string("resampler.attn.") + name + ".weight", {128, 128});
            weight(std::string("resampler.attn.") + name + ".bias", {128});
        }
        for (const auto* name : {"q", "kv", "post"}) {
            weight(std::string("resampler.ln_") + name + ".weight", {128}, true);
            weight(std::string("resampler.ln_") + name + ".bias", {128});
        }
    }
    std::vector<float> infer_resampler(const std::shared_ptr<ov::Model>& model) {
        auto request = ov::Core()
                           .compile_model(model,
                                          "CPU",
                                          ov::hint::inference_precision(ov::element::f32),
                                          ov::hint::dynamic_quantization_group_size(0),
                                          ov::inference_num_threads(2))
                           .create_infer_request();
        ov::Tensor pixels(ov::element::f32, {1, 3, 4, 8});
        for (size_t i = 0; i < pixels.get_size(); ++i)
            pixels.data<float>()[i] = .03f * std::sin(float(i));
        request.set_tensor("vision.pixel_values", pixels);
        ov::Tensor ids(ov::element::i32, {1, 1, 1, 8});
        ov::Tensor pos_h(ov::element::f32, {1, 1, 8, 1});
        ov::Tensor pos_w(ov::element::f32, {1, 1, 8, 1});
        for (size_t i = 0; i < 8; ++i) {
            ids.data<int32_t>()[i] = int32_t(i);
            pos_h.data<float>()[i] = float(i / 4);
            pos_w.data<float>()[i] = float(i % 4);
        }
        request.set_tensor("vision.position_ids", ids);
        request.set_tensor("vision.position_h", pos_h);
        request.set_tensor("vision.position_w", pos_w);
        request.infer();
        const auto output = request.get_output_tensor();
        EXPECT_EQ(output.get_shape(), (ov::Shape{1, 1, 3, 128}));
        const auto* values = output.data<const float>();
        return std::vector<float>(values, values + output.get_size());
    }
    void gemma3n_vision() {
        writer.kv_bool("clip.has_vision_encoder", true);
        writer.kv_str("clip.vision.projector_type", "gemma3nv");
        writer.kv_u32("clip.vision.embedding_length", 8);
        writer.kv_u32("clip.vision.image_size", 8);
        weight("v.conv_stem.conv.weight", {3, 3, 3, 8});
        weight("v.blk.0.0.conv_exp.weight", {3, 3, 8, 8});
        weight("v.blk.0.0.conv_pwl.weight", {1, 1, 8, 8});
        weight("mm.soft_emb_norm.weight", {8}, true);
        weight("mm.input_projection.weight", {8, 6});
    }
};

TEST_F(GGUFMMProj, SeparatorWeightsPreserveMetadataAndNativeEmbeddings) {
    encoder("vision", "gemma3");
    auto baseline = convert(".baseline.gguf");
    ov::Core core;
    ov::Tensor pixels(ov::element::f32, {1, 3, 8, 8});
    for (size_t i = 0; i < pixels.get_size(); ++i)
        pixels.data<float>()[i] = .03f * std::sin(float(i));
    const auto infer = [&](const std::shared_ptr<ov::Model>& candidate) {
        auto request = core.compile_model(candidate,
                                          "CPU",
                                          ov::hint::inference_precision(ov::element::f32),
                                          ov::hint::dynamic_quantization_group_size(0),
                                          ov::inference_num_threads(2))
                           .create_infer_request();
        request.set_input_tensor(pixels);
        request.infer();
        const auto output = request.get_output_tensor();
        const auto* values = output.data<const float>();
        return std::vector<float>(values, values + output.get_size());
    };
    const auto expected = infer(baseline);
    for (const auto* name : {"v.image_newline", "v.view_seperator", "model.image_newline"})
        EXPECT_FALSE(baseline->has_rt_info({"gguf_mmproj", name}));
    writer.tensor("v.image_newline", {6}, {1.f, .5f, -2.f, 0.f, 4.f, -.25f});
    writer.tensor("model.image_newline", {6}, {2.f, -3.f, .125f, 4.f, 0.f, -.75f});
    const std::vector<ov::float16> separator{3.f, -1.f, .25f, 2.f, 0.f, -.5f};
    const auto* bytes = reinterpret_cast<const uint8_t*>(separator.data());
    constexpr uint32_t ggml_f16 = 1;
    writer.raw_tensor("v.view_seperator",
                      {6},
                      ggml_f16,
                      std::vector<uint8_t>(bytes, bytes + separator.size() * sizeof(ov::float16)));
    auto model = convert();
    ASSERT_EQ(model->inputs().size(), 1);
    ASSERT_EQ(model->outputs().size(), 1);
    EXPECT_EQ(model->input().get_names(), baseline->input().get_names());
    EXPECT_EQ(model->input().get_partial_shape(), baseline->input().get_partial_shape());
    EXPECT_EQ(model->output().get_names(), baseline->output().get_names());
    EXPECT_EQ(model->output().get_shape(), (ov::Shape{1, 1, 4, 6}));
    EXPECT_EQ(model->get_ordered_ops().size(), baseline->get_ordered_ops().size());
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "v.image_newline"}), "1,0.5,-2,0,4,-0.25");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "v.view_seperator"}), "3,-1,0.25,2,0,-0.5");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "model.image_newline"}), "2,-3,0.125,4,0,-0.75");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = core.read_model(path + ".xml");
    for (const auto* name : {"v.image_newline", "v.view_seperator", "model.image_newline"})
        EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", name}),
                  model->get_rt_info<std::string>({"gguf_mmproj", name}));
    for (const auto& candidate : {model, restored}) {
        const auto adapted = ov::frontend::gguf::adapt_to_genai(candidate).at("vision_embeddings");
        for (const auto* name : {"v.image_newline", "v.view_seperator", "model.image_newline"})
            EXPECT_EQ(adapted->get_rt_info<std::string>({"gguf_mmproj", name}),
                      model->get_rt_info<std::string>({"gguf_mmproj", name}));
    }
    for (const auto& candidate : {baseline, model, restored}) {
        const auto values = infer(candidate);
        ASSERT_EQ(values.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i)
            EXPECT_NEAR(values[i], expected[i], 1e-6f) << i;
    }
}

TEST_F(GGUFMMProj, SeparatorWeightsUseClassicLocale) {
    encoder("vision", "gemma3");
    writer.tensor("v.image_newline", {3}, {1.f, .5f, -.25f});
    std::shared_ptr<ov::Model> model;
    {
        ScopedGlobalLocale locale(std::locale(std::locale::classic(), new CommaDecimalPoint));
        model = convert();
    }
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "v.image_newline"}), "1,0.5,-0.25");
}

TEST_F(GGUFMMProj, MiniCPMLearnedPositionGridIsIndependentOfResizeMetadata) {
    encoder("vision", "minicpmv4_7", 4900);
    weight("mm.up.weight", {32, 12});
    weight("mm.down.weight", {12, 6});
    auto model = convert();
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.position_grid_size"}), "70");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "clip.vision.image_size"}), "8");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "vision.position_grid_size"}), "70");
}

TEST_F(GGUFMMProj, BuiltInProjectorsAcceptSupportedTensorTypes) {
    using namespace ov::frontend::gguf;
    ProjectorRegistry registry;
    for (const auto& [type, name] : {std::pair{"minicpmv4_7", "mm.up.weight"},
                                     std::pair{"qwen3a", "a.conv_out.weight"},
                                     std::pair{"qwen3tts_spkenc", "mm.a.fc.weight"}}) {
        const auto modality = std::string(type) == "minicpmv4_7" ? "vision" : "audio";
        const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/mmproj_accuracy/" + type + ".npz");
        const ov_gguf_test::TemporaryGguf file(ov_gguf_test::npz_array(arrays, "model"));
        for (const auto qtype : {GGUF_TYPE_BF16, GGUF_TYPE_Q8_0}) {
            if (std::string(type) == "qwen3tts_spkenc" && qtype == GGUF_TYPE_Q8_0)
                continue;
            SCOPED_TRACE(std::string(type) + ":" + std::to_string(qtype));
            auto loaded = get_gguf_data(file.path);
            ov_gguf_test::quantize_weight(std::get<1>(loaded), name, qtype);
            const detail::MetadataStore meta_store{std::get<0>(loaded)};
            const GgufMetadata metadata(meta_store);
            detail::WeightStore store{std::get<1>(loaded)};
            const auto definition = registry.find(metadata, modality, type);
            ASSERT_TRUE(definition);
            GgufGraphContext graph(BuildContext{metadata, "clip", &store, &registry});
            const auto result = definition->build(graph);
            ASSERT_TRUE(result.output);
            EXPECT_EQ(result.output.type(), ov::element::f32);
        }
    }
}

TEST_F(GGUFMMProj, TensorSourceTypesSurviveWeightConversion) {
    using namespace ov::frontend::gguf;
    std::unordered_map<std::string, GGUFMetaData> metadata;
    const detail::MetadataStore meta_store{metadata};
    GgufWeightTable weights{{"conv.weight", ov::Tensor(ov::element::bf16, {1})},
                            {"norm.bias", ov::Tensor(ov::element::f32, {1})}};
    detail::WeightStore store{weights};
    GgufGraphContext graph(BuildContext{GgufMetadata(meta_store), "clip", &store});
    EXPECT_EQ(graph.tensors().require("conv.weight").type(), ov::element::f32);
    EXPECT_EQ(graph.tensors().source_type("conv.weight"), std::optional<uint32_t>{GGUF_TYPE_BF16});
    EXPECT_EQ(graph.tensors().source_type("norm.bias"), std::optional<uint32_t>{GGUF_TYPE_F32});
    EXPECT_FALSE(graph.tensors().source_type("missing.weight"));
    EXPECT_EQ(graph.tensors().source_types(), (std::set<uint32_t>{GGUF_TYPE_F32, GGUF_TYPE_BF16}));
}

TEST_F(GGUFMMProj, GeneratedAudioAcceptsSupportedTensorTypes) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/mmproj_accuracy/qwen3tts_gen.npz");
    const ov_gguf_test::TemporaryGguf file(ov_gguf_test::npz_array(arrays, "model"));
    for (const auto type : {GGUF_TYPE_BF16, GGUF_TYPE_Q8_0}) {
        SCOPED_TRACE(type);
        auto loaded = get_gguf_data(file.path);
        ov_gguf_test::quantize_weight(std::get<1>(loaded), "a.gen.wav.tfm.in_proj.weight", type);
        const detail::MetadataStore meta_store{std::get<0>(loaded)};
        detail::WeightStore store{std::get<1>(loaded)};
        auto builder = make_mmproj_builder(BuildContext{GgufMetadata(meta_store), "clip", &store});
        std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(builder->build());
        FrontEnd frontend;
        const auto model = frontend.convert(frontend.load(decoder));
        EXPECT_NO_THROW(model->output("gen_audio.waveform"));
        EXPECT_NO_THROW(model->output("gen_audio.codes"));
    }
}

TEST_F(GGUFMMProj, Qwen3TTSCombinedProjectorExposesAllGenAIComponents) {
    using namespace ov::frontend::gguf;
    const auto generation_arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/mmproj_accuracy/qwen3tts_gen.npz");
    const auto speaker_arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/mmproj_accuracy/qwen3tts_spkenc.npz");
    const ov_gguf_test::TemporaryGguf generation_file(ov_gguf_test::npz_array(generation_arrays, "model"));
    const ov_gguf_test::TemporaryGguf speaker_file(ov_gguf_test::npz_array(speaker_arrays, "model"));
    auto generation = get_gguf_data(generation_file.path);
    auto speaker = get_gguf_data(speaker_file.path);
    auto& metadata = std::get<0>(generation);
    auto& weights = std::get<1>(generation);
    for (const auto& [name, value] : std::get<0>(speaker)) {
        if (name == "clip.has_audio_encoder" || name.rfind("clip.audio.", 0) == 0)
            metadata[name] = value;
    }
    for (const auto& [name, weight] : std::get<1>(speaker))
        ASSERT_TRUE(weights.emplace(name, weight).second);
    const detail::MetadataStore meta_store{metadata};
    detail::WeightStore store{weights};
    auto builder = make_mmproj_builder(BuildContext{GgufMetadata(meta_store), "clip", &store});
    std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(builder->build());
    FrontEnd frontend;
    const auto converted = frontend.convert(frontend.load(decoder));
    for (const auto& source : {converted, ov_gguf_test::reload_ir_model(converted)}) {
        const auto models = adapt_to_genai(source);
        ASSERT_EQ(models.size(), 3);
        EXPECT_NO_THROW(models.at("audio_embeddings")->output("audio_features"));
        EXPECT_NO_THROW(models.at("audio_generation_predictor")->output("gen_audio.codes"));
        EXPECT_NO_THROW(models.at("audio_generation_codec")->output("gen_audio.waveform"));
        EXPECT_NO_THROW(models.at("audio_generation_codec")->input("gen_audio.state_in.tfm_pos"));
        EXPECT_NO_THROW(models.at("audio_generation_codec")->output("gen_audio.state_out.tfm_pos"));
    }
}

TEST_F(GGUFMMProj, GeneratedAudioRejectsUnknownType) {
    writer.kv_bool("clip.has_gen_audio_encoder", true);
    writer.kv_str("clip.gen.audio.projector_type", "unknown_gen");
    weight("test.weight", {1});
    OV_EXPECT_THROW(convert(),
                    ov::Exception,
                    testing::HasSubstr("unsupported generated audio projector 'unknown_gen'"));
}

TEST_F(GGUFMMProj, MiniCPMRejectsNonSquareLearnedPositionGrid) {
    encoder("vision", "minicpmv4_7", 15);
    OV_EXPECT_THROW(convert(), ov::Exception, testing::HasSubstr("square learned position grid"));
}

TEST_F(GGUFMMProj, ExtensionAddsOneBranchAlongsideBuiltinVision) {
    using namespace ov::frontend::gguf;
    encoder("vision", "gemma3");
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "custom-audio");
    ASSERT_TRUE(writer.write(path));
    FrontEnd frontend;
    std::shared_ptr<ArchitectureExtension> extension = std::make_shared<ProjectorExtension>(ProjectorDefinition{
        "clip.audio.custom",
        "clip",
        "audio",
        "custom-audio",
        [](GgufGraphContext& graph) {
            auto input = graph.add_input("audio.custom", ov::element::f32, {1, 1, 2, 3});
            return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.0f}, {"bias", 0.0f}}),
                                   {{"audio.merge", "1"}}};
        },
        {}});
    frontend.add_extension(extension);
    auto model = frontend.convert(frontend.load(path));
    ASSERT_EQ(model->inputs().size(), 2);
    ASSERT_EQ(model->outputs().size(), 2);
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "custom-audio");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "gemma3");
    auto request = ov::Core{}.compile_model(model, "CPU").create_infer_request();
    auto audio = request.get_tensor("audio.custom");
    std::fill_n(audio.data<float>(), audio.get_size(), 3.0f);
    auto vision = request.get_tensor("vision.pixel_values");
    std::fill_n(vision.data<float>(), vision.get_size(), 0.0f);
    request.infer();
    auto output = request.get_tensor("audio.embeddings");
    for (size_t i = 0; i < output.get_size(); ++i)
        EXPECT_FLOAT_EQ(output.data<float>()[i], 6.0f);
    FrontEnd isolated;
    auto vision_only = isolated.convert(isolated.load(path));
    ASSERT_EQ(vision_only->outputs().size(), 1);
    EXPECT_EQ(vision_only->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "custom-audio");
    EXPECT_EQ(vision_only->get_rt_info<std::string>({"gguf_mmproj", "audio.supported"}), "false");
}

TEST_F(GGUFMMProj, ExtensionReusesBuiltinProjectorAndReplacementIsExplicit) {
    using namespace ov::frontend::gguf;
    encoder("vision", "custom-gemma3");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{"clip.vision.alias",
                                   "clip",
                                   "vision",
                                   "custom-gemma3",
                                   [](GgufGraphContext& graph) {
                                       return build_builtin_projector(graph, "vision", "gemma3");
                                   },
                                   {}};
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition));
    auto model = frontend.convert(frontend.load(path));
    EXPECT_EQ(model->output().get_shape(), (ov::Shape{1, 1, 4, 6}));
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "custom-gemma3");
    using Adapter = pass::AdaptMmprojToGenAI;
    auto adapted = model->clone();
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    ASSERT_TRUE(adapter.run_on_model(adapted));
    EXPECT_EQ(adapter.get_vision_models().at("vision_embeddings"), adapted);
    EXPECT_THROW(frontend.add_extension(std::make_shared<ProjectorExtension>(definition)), ov::Exception);
    definition.build = [](GgufGraphContext& graph) {
        return ProjectorResult{graph.add_input("replacement", ov::element::f32, {1, 1, 2, 3}), {}};
    };
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace));
    EXPECT_EQ(frontend.convert(frontend.load(path))->output().get_shape(), (ov::Shape{1, 1, 2, 3}));
    definition.id = "missing";
    EXPECT_THROW(frontend.add_extension(std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace)),
                 ov::Exception);
}

TEST_F(GGUFMMProj, ReplacementProjectorKeepsExplicitUnsupportedGenAILayout) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    encoder("vision", "gemma3");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{"clip.vision.gemma3",
                                   "clip",
                                   "vision",
                                   "gemma3",
                                   [](GgufGraphContext& graph) {
                                       auto result = build_builtin_projector(graph, "vision", "gemma3");
                                       result.genai_layout = ProjectorLayout::Unsupported;
                                       return result;
                                   },
                                   {}};
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace));
    auto model = frontend.convert(frontend.load(path));
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.genai_layout"}), "unsupported");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    OV_EXPECT_THROW(adapter.run_on_model(restored), ov::Exception, testing::HasSubstr("no GenAI vision layout"));
    EXPECT_TRUE(adapter.get_vision_models().empty());
}

TEST_F(GGUFMMProj, ReplacementProjectorWithoutGenAILayoutDoesNotInheritBuiltinRecipe) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    encoder("vision", "gemma3");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{
        "clip.vision.gemma3",
        "clip",
        "vision",
        "gemma3",
        [](GgufGraphContext& graph) {
            return ProjectorResult{graph.add_input("vision.custom", ov::element::f32, {1, 1, 2, 3}), {}};
        },
        {}};
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace));
    auto model = frontend.convert(frontend.load(path));
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.genai_layout"}), "unsupported");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    for (const auto& source : {model, restored}) {
        const auto parameters = source->get_parameters();
        const auto results = source->get_results();
        Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        OV_EXPECT_THROW(adapter.run_on_model(source),
                        ov::Exception,
                        testing::HasSubstr("no GenAI vision layout for mmproj contract 'unsupported'"));
        EXPECT_TRUE(adapter.get_vision_models().empty());
        EXPECT_EQ(source->get_parameters(), parameters);
        EXPECT_EQ(source->get_results(), results);
        EXPECT_NO_THROW(Adapter(Adapter::Modality::VISION).run_on_model(source));
        EXPECT_EQ(source->input().get_any_name(), "custom");
    }
}

TEST_F(GGUFMMProj, CustomProjectorOverridesSerializableGenAILayout) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "custom-layout");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{
        "clip.vision.custom-layout",
        "clip",
        "vision",
        "custom-layout",
        [](GgufGraphContext& graph) {
            auto input = graph.add_input("vision.custom_pixels", ov::element::f32, {1, 1, 2, 3});
            return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.f}, {"bias", 0.f}}),
                                   {},
                                   ProjectorLayout::Image};
        },
        {},
        ProjectorLayout::PaddedPatches};
    FrontEnd frontend;
    auto extension = std::make_shared<ProjectorExtension>(definition);
    frontend.add_extension(extension);
    auto model = frontend.convert(frontend.load(path));
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.genai_layout"}), "image");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    ASSERT_TRUE(adapter.run_on_model(restored));
    ASSERT_EQ(adapter.get_vision_models().size(), 1);
    EXPECT_EQ(adapter.get_vision_models().at("vision_embeddings"), restored);
    EXPECT_EQ(restored->input().get_any_name(), "custom_pixels");
    auto request = ov::Core{}.compile_model(restored, "CPU").create_infer_request();
    std::fill_n(request.get_input_tensor().data<float>(), 6, 3.f);
    request.infer();
    EXPECT_EQ(request.get_output_tensor().get_shape(), (ov::Shape{1, 2, 3}));
    for (size_t i = 0; i < 6; ++i)
        EXPECT_FLOAT_EQ(request.get_output_tensor().data<float>()[i], 6.f);

    definition.build = [](GgufGraphContext& graph) {
        return ProjectorResult{graph.add_input("vision.replacement", ov::element::f32, {1, 1, 2, 3}), {}};
    };
    definition.genai_layout = ProjectorLayout::Image;
    auto replacement_extension = std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace);
    frontend.add_extension(replacement_extension);
    auto replacement = frontend.convert(frontend.load(path));
    EXPECT_EQ(replacement->get_rt_info<std::string>({"gguf_mmproj", "vision.genai_layout"}), "image");
    ASSERT_TRUE(adapter.run_on_model(replacement));
    EXPECT_EQ(replacement->input().get_any_name(), "replacement");
}

TEST_F(GGUFMMProj, Lfm3BuilderDeclaresSingleFrameWithoutSecondPatchWeight) {
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "lfm3vl");
    for (const auto& [key, value] : std::map<std::string, uint32_t>{{"embedding_length", 8},
                                                                    {"block_count", 1},
                                                                    {"attention.head_count", 2},
                                                                    {"attention.head_count_kv", 1},
                                                                    {"patch_size", 16}})
        writer.kv_u32("clip.vision." + key, value);
    writer.kv_f32("clip.vision.attention.layer_norm_epsilon", 1e-5f);
    weight("v.patch_embd.weight", {16, 16, 3, 8});
    for (const auto* name : {"v.embedding_norm", "v.blk.0.ln1", "v.blk.0.ln2", "mm.input_norm"})
        weight(std::string(name) + ".weight", {8}, true);
    weight("mm.input_norm.bias", {8});
    for (const auto* name : {"attn_q", "attn_out"})
        weight(std::string("v.blk.0.") + name + ".weight", {8, 8});
    for (const auto* name : {"attn_k", "attn_v"})
        weight(std::string("v.blk.0.") + name + ".weight", {8, 4});
    for (const auto* name : {"attn_q_norm", "attn_k_norm"})
        weight(std::string("v.blk.0.") + name + ".weight", {4}, true);
    for (const auto* name : {"ffn_gate", "ffn_up"})
        weight(std::string("v.blk.0.") + name + ".weight", {8, 12});
    weight("v.blk.0.ffn_down.weight", {12, 8});
    weight("mm.0.weight", {32, 12});
    weight("mm.0.bias", {12});
    weight("mm.2.weight", {12, 6});
    weight("mm.2.bias", {6});
    auto model = convert();
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.temporal_patch_size"}), "1");
    EXPECT_EQ(model->get_parameters().size(), 2);
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    ASSERT_TRUE(Adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS).run_on_model(model));
    EXPECT_EQ(model->input().get_partial_shape(), (ov::PartialShape{-1, -1, -1, 768}));
}

TEST_F(GGUFMMProj, ArbitraryProjectorCallbacksOverrideRecipesAndDefinitions) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "custom-callback");
    ASSERT_TRUE(writer.write(path));
    const auto scale = [](float factor) -> ModelAdapterFn {
        return [factor](const std::shared_ptr<ov::Model>& model) {
            auto result = model->get_results().front();
            auto multiplier = ov::op::v0::Constant::create(ov::element::f32, {}, {factor});
            auto output = std::make_shared<ov::op::v1::Multiply>(result->input_value(0), multiplier);
            output->output(0).set_names({"custom_features"});
            result->input(0).replace_source_output(output);
            return ModelAdapterResult{model, {{"custom_vision", model}}};
        };
    };
    for (const int selection : {0, 1, 2}) {
        SCOPED_TRACE(selection);
        std::optional<ModelAdapterFn> callback;
        if (selection == 1)
            callback = scale(5.f);
        else if (selection == 2)
            callback = ModelAdapterFn{};
        ProjectorDefinition definition{
            "clip.vision.custom-callback",
            "clip",
            "vision",
            "custom-callback",
            [callback](GgufGraphContext& graph) {
                auto input = graph.add_input("vision.custom_pixels", ov::element::f32, {1, 1, 2, 3});
                return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.f}, {"bias", 0.f}}),
                                       {},
                                       ProjectorLayout::Image,
                                       callback};
            },
            {},
            ProjectorLayout::PaddedPatches,
            scale(3.f)};
        FrontEnd frontend;
        auto extension = std::make_shared<ProjectorExtension>(definition);
        frontend.add_extension(extension);
        auto model = frontend.convert(frontend.load(path));
        ov::serialize(model, path + ".xml", path + ".bin");
        auto restored = ov::Core{}.read_model(path + ".xml");
        Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        ASSERT_TRUE(adapter.run_on_model(restored));
        auto baseline = ov::Core{}.compile_model(restored, "CPU").create_infer_request();
        std::fill_n(baseline.get_input_tensor().data<float>(), 6, 1.f);
        baseline.infer();
        EXPECT_FLOAT_EQ(baseline.get_output_tensor().data<float>()[0], 2.f);
        ASSERT_TRUE(adapter.run_on_model(model));
        EXPECT_EQ(adapter.get_vision_models().at(selection == 2 ? "vision_embeddings" : "custom_vision"), model);
        auto request = ov::Core{}.compile_model(model, "CPU").create_infer_request();
        std::fill_n(request.get_input_tensor().data<float>(), 6, 1.f);
        request.infer();
        for (size_t i = 0; i < 6; ++i)
            EXPECT_FLOAT_EQ(request.get_output_tensor().data<float>()[i],
                            selection == 0   ? 6.f
                            : selection == 1 ? 10.f
                                             : 2.f);
        // Release the memory-mapped IR before rewriting its weights on Windows.
        baseline = ov::InferRequest{};
        restored.reset();
        EXPECT_NO_THROW(ov::serialize(model, path + ".xml", path + ".bin"));
    }
}

TEST_F(GGUFMMProj, ProjectorCallbackCanReplaceThePrimaryGraph) {
    using namespace ov::frontend::gguf;
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "custom-replacement");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{
        "clip.vision.custom-replacement",
        "clip",
        "vision",
        "custom-replacement",
        [](GgufGraphContext& graph) {
            return ProjectorResult{graph.add_input("vision.source", ov::element::f32, {1, 1, 2, 3}), {}};
        },
        {},
        {},
        [](const std::shared_ptr<ov::Model>&) {
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 3});
            input->set_friendly_name("callback_values");
            input->output(0).set_names({"callback_values"});
            auto bias = ov::op::v0::Constant::create(ov::element::f32, {}, {7.f});
            auto output = std::make_shared<ov::op::v1::Add>(input, bias);
            output->output(0).set_names({"callback_features"});
            auto replacement = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
            replacement->set_rt_info(std::string("replacement"), {"custom_adapter"});
            return ModelAdapterResult{replacement, {{"custom_replacement", replacement}}};
        }};
    FrontEnd frontend;
    auto extension = std::make_shared<ProjectorExtension>(definition);
    frontend.add_extension(extension);
    auto model = frontend.convert(frontend.load(path));
    using Adapter = pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    ASSERT_TRUE(adapter.run_on_model(model));
    EXPECT_EQ(adapter.get_vision_models().at("custom_replacement"), model);
    EXPECT_EQ(model->input().get_any_name(), "callback_values");
    EXPECT_EQ(model->get_rt_info<std::string>({"custom_adapter"}), "replacement");
    auto request = ov::Core{}.compile_model(model, "CPU").create_infer_request();
    ov::Tensor data(ov::element::f32, {2, 3});
    std::fill_n(data.data<float>(), data.get_size(), 4.f);
    request.set_input_tensor(data);
    request.infer();
    for (size_t i = 0; i < 6; ++i)
        EXPECT_FLOAT_EQ(request.get_output_tensor().data<float>()[i], 11.f);
}

TEST_F(GGUFMMProj, GenAILayoutsPreserveRuntimeInfo) {
    using ov::op::v0::Constant;
    using ov::op::v0::Parameter;
    using ov::op::v0::Result;

    auto pixels = std::make_shared<Parameter>(ov::element::f32, ov::Shape{1, 3, 2, 2});
    pixels->set_friendly_name("vision.pixel_values");
    pixels->output(0).set_names({"vision.pixel_values"});
    auto image_features =
        std::make_shared<ov::op::v1::Reshape>(pixels, Constant::create(ov::element::i64, {4}, {1, 1, 1, 12}), false);
    pixels->get_rt_info()[ov::FusedNames::get_type_info_static()] = ov::FusedNames("vision_input");
    image_features->get_rt_info()[ov::FusedNames::get_type_info_static()] = ov::FusedNames("vision_features");
    auto image_result = std::make_shared<Result>(image_features);
    image_result->output(0).set_names({"vision.embeddings"});
    image_result->get_rt_info()[ov::FusedNames::get_type_info_static()] = ov::FusedNames("vision_result");
    auto vision = std::make_shared<ov::Model>(ov::ResultVector{image_result}, ov::ParameterVector{pixels});
    vision->set_rt_info(std::string("custom"), {"gguf_mmproj", "vision.projector"});
    vision->set_rt_info(std::string("batched_image"), {"gguf_mmproj", "vision.genai_layout"});

    auto adapted_vision = ov::frontend::gguf::adapt_to_genai(vision).at("vision_embeddings");
    const auto has_fused_name = [](const std::shared_ptr<ov::Node>& node, const std::string& name) {
        const auto found = node->get_rt_info().find(ov::FusedNames::get_type_info_static());
        if (found == node->get_rt_info().end())
            return false;
        const auto names = found->second.as<ov::FusedNames>().getVectorNames();
        return std::find(names.begin(), names.end(), name) != names.end();
    };
    EXPECT_TRUE(has_fused_name(adapted_vision->get_parameters().front(), "vision_input"));
    std::shared_ptr<ov::op::v0::TensorIterator> iterator;
    for (const auto& node : adapted_vision->get_ops()) {
        if (auto candidate = ov::as_type_ptr<ov::op::v0::TensorIterator>(node))
            iterator = std::move(candidate);
    }
    ASSERT_TRUE(iterator);
    EXPECT_TRUE(has_fused_name(iterator, "vision_features"));
    EXPECT_TRUE(has_fused_name(iterator, "vision_result"));
    EXPECT_TRUE(has_fused_name(adapted_vision->get_results().front(), "vision_result"));

    auto features = std::make_shared<Parameter>(ov::element::f32, ov::Shape{1, 1, 4, 8});
    features->set_friendly_name("audio.features");
    features->output(0).set_names({"audio.features"});
    auto audio_embeddings =
        std::make_shared<ov::op::v1::Multiply>(features, Constant::create(ov::element::f32, {}, {1.f}));
    auto audio_result = std::make_shared<Result>(audio_embeddings);
    audio_result->output(0).set_names({"audio.embeddings"});
    auto audio = std::make_shared<ov::Model>(ov::ResultVector{audio_result}, ov::ParameterVector{features});
    audio->set_rt_info(std::string("gemma4a"), {"gguf_mmproj", "audio.projector"});
    audio->set_rt_info(std::string("gemma4"), {"gguf_mmproj", "audio.genai_layout"});
    features->get_rt_info()[ov::FusedNames::get_type_info_static()] = ov::FusedNames("audio_input");
    audio_result->get_rt_info()[ov::FusedNames::get_type_info_static()] = ov::FusedNames("audio_result");

    auto adapted_audio = ov::frontend::gguf::adapt_to_genai(audio).at("audio_embeddings");
    const auto adapted_features = std::find_if(adapted_audio->get_parameters().begin(),
                                               adapted_audio->get_parameters().end(),
                                               [](const auto& parameter) {
                                                   return parameter->get_friendly_name() == "input_features";
                                               });
    ASSERT_NE(adapted_features, adapted_audio->get_parameters().end());
    EXPECT_TRUE(has_fused_name(*adapted_features, "audio_input"));
    size_t converts = 0;
    size_t reductions = 0;
    size_t slices = 0;
    size_t transposes = 0;
    size_t unsqueezes = 0;
    for (const auto& node : adapted_audio->get_ops()) {
        if (ov::is_type<ov::op::v0::Convert>(node)) {
            ++converts;
            EXPECT_TRUE(has_fused_name(node, "audio_input"));
        } else if (ov::is_type<ov::op::v1::ReduceSum>(node)) {
            ++reductions;
            EXPECT_TRUE(has_fused_name(node, "audio_input"));
        } else if (ov::is_type<ov::op::v8::Slice>(node)) {
            ++slices;
            EXPECT_TRUE(has_fused_name(node, "audio_input"));
        } else if (ov::is_type<ov::op::v1::Transpose>(node)) {
            ++transposes;
            EXPECT_TRUE(has_fused_name(node, "audio_input"));
        } else if (ov::is_type<ov::op::v0::Unsqueeze>(node)) {
            ++unsqueezes;
            EXPECT_TRUE(has_fused_name(node, "audio_input"));
        }
    }
    EXPECT_EQ(converts, 1);
    EXPECT_EQ(reductions, 1);
    EXPECT_EQ(slices, 1);
    EXPECT_EQ(transposes, 1);
    EXPECT_EQ(unsqueezes, 1);

    size_t shape_ofs = 0;
    size_t gathers = 0;
    size_t broadcasts = 0;
    for (const auto& node : adapted_audio->get_ops()) {
        if (ov::is_type<ov::op::v3::ShapeOf>(node)) {
            ++shape_ofs;
            EXPECT_TRUE(has_fused_name(node, "audio_result"));
        } else if (ov::is_type<ov::op::v8::Gather>(node)) {
            ++gathers;
            EXPECT_TRUE(has_fused_name(node, "audio_result"));
        } else if (ov::is_type<ov::op::v3::Broadcast>(node)) {
            ++broadcasts;
            EXPECT_TRUE(has_fused_name(node, "audio_result"));
        }
    }
    EXPECT_EQ(shape_ofs, 1);
    EXPECT_EQ(gathers, 1);
    EXPECT_EQ(broadcasts, 1);
    ASSERT_EQ(adapted_audio->get_results().size(), 2u);
    EXPECT_TRUE(has_fused_name(adapted_audio->get_results().back(), "audio_result"));
}

TEST_F(GGUFMMProj, AudioLayoutUsesExplicitBuilderContractForAliases) {
    using namespace ov::frontend::gguf;
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "gemma4a-alias");
    ASSERT_TRUE(writer.write(path));

    FrontEnd frontend;
    auto extension = std::make_shared<ProjectorExtension>(
        ProjectorDefinition{"clip.audio.gemma4a-alias",
                            "clip",
                            "audio",
                            "gemma4a-alias",
                            [](GgufGraphContext& graph) {
                                ProjectorResult result;
                                result.output = graph.add_input("audio.features", ov::element::f32, {1, 1, 4, 8});
                                result.audio_layout = AudioLayout::Gemma4;
                                return result;
                            },
                            {}});
    frontend.add_extension(extension);
    auto converted = frontend.convert(frontend.load(path));
    EXPECT_EQ(converted->get_rt_info<std::string>({"gguf_mmproj", "audio.genai_layout"}), "gemma4");

    auto adapted = adapt_to_genai(converted).at("audio_embeddings");
    EXPECT_NO_THROW(adapted->input("input_features"));
    EXPECT_NO_THROW(adapted->input("input_features_mask"));
    ASSERT_EQ(adapted->get_results().size(), 2u);
    EXPECT_EQ(adapted->output(1).get_any_name(), "attention_mask");
}

TEST_F(GGUFMMProj, AudioReplacementDoesNotInheritGemmaLayoutFromProjectorName) {
    using namespace ov::frontend::gguf;
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "gemma4a");
    ASSERT_TRUE(writer.write(path));

    FrontEnd frontend;
    auto extension = std::make_shared<ProjectorExtension>(
        ProjectorDefinition{
            "clip.audio.gemma4a",
            "clip",
            "audio",
            "gemma4a",
            [](GgufGraphContext& graph) {
                return ProjectorResult{graph.add_input("replacement_features", ov::element::f32, {1, 1, 4, 8}), {}};
            },
            {}},
        RegistrationMode::Replace);
    frontend.add_extension(extension);
    auto converted = frontend.convert(frontend.load(path));
    EXPECT_EQ(converted->get_rt_info<std::string>({"gguf_mmproj", "audio.genai_layout"}), "unsupported");

    auto adapted = adapt_to_genai(converted).at("audio_embeddings");
    EXPECT_NO_THROW(adapted->input("replacement_features"));
    EXPECT_THROW(adapted->input("input_features"), ov::Exception);
    ASSERT_EQ(adapted->get_results().size(), 1u);
}

TEST_F(GGUFMMProj, AdaptToGenAIRespectsAudioAdapterModels) {
    using namespace ov::frontend::gguf;
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "custom-audio");
    ASSERT_TRUE(writer.write(path));

    for (const bool named_models : {false, true}) {
        SCOPED_TRACE(named_models);
        FrontEnd frontend;
        auto extension = std::make_shared<ProjectorExtension>(ProjectorDefinition{
            "clip.audio.custom-audio",
            "clip",
            "audio",
            "custom-audio",
            [](GgufGraphContext& graph) {
                auto input = graph.add_input("audio.custom", ov::element::f32, {1, 1, 2, 3});
                return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.f}, {"bias", 0.f}}), {}};
            },
            {},
            {},
            [named_models](const std::shared_ptr<ov::Model>&) {
                auto make_model = [](const std::string& input_name, const std::string& output_name) {
                    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 3});
                    input->set_friendly_name(input_name);
                    input->output(0).set_names({input_name});
                    auto output = std::make_shared<ov::op::v1::Multiply>(
                        input,
                        ov::op::v0::Constant::create(ov::element::f32, {}, {2.f}));
                    output->output(0).set_names({output_name});
                    return std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
                };
                auto primary = make_model("custom_audio_values", "custom_audio_features");
                ModelMap models;
                if (named_models)
                    models = {{"custom_audio", primary},
                              {"audio_auxiliary", make_model("auxiliary_values", "auxiliary_features")}};
                return ModelAdapterResult{primary, std::move(models)};
            }});
        frontend.add_extension(extension);
        auto converted = frontend.convert(frontend.load(path));
        auto models = adapt_to_genai(converted);
        if (named_models) {
            ASSERT_EQ(models.size(), 2u);
            EXPECT_EQ(models.at("custom_audio")->input().get_any_name(), "custom_audio_values");
            EXPECT_EQ(models.at("audio_auxiliary")->output().get_any_name(), "auxiliary_features");
            EXPECT_FALSE(models.count("audio_embeddings"));
        } else {
            ASSERT_EQ(models.size(), 1u);
            EXPECT_EQ(models.at("audio_embeddings")->input().get_any_name(), "custom_audio_values");
        }
    }
}

TEST_F(GGUFMMProj, EmbeddingsCallbacksOverrideBothModalitiesWithOptionalModelMaps) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    for (const std::string modality : {"vision", "audio"}) {
        writer.kv_bool("clip.has_" + modality + "_encoder", true);
        writer.kv_str("clip." + modality + ".projector_type", "custom-embeddings");
    }
    ASSERT_TRUE(writer.write(path));
    for (const bool named_models : {false, true}) {
        SCOPED_TRACE(named_models);
        std::map<std::string, size_t> calls;
        std::shared_ptr<ov::Model> working;
        FrontEnd frontend;
        for (const std::string modality : {"vision", "audio"}) {
            ProjectorDefinition definition{
                "clip." + modality + ".custom-embeddings",
                "clip",
                modality,
                "custom-embeddings",
                [modality](GgufGraphContext& graph) {
                    auto input = graph.add_input(modality + ".custom_values", ov::element::f32, {1, 1, 2, 3});
                    return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.f}, {"bias", 0.f}}),
                                           {}};
                },
                {},
                {},
                [modality, named_models, &calls, &working](const std::shared_ptr<ov::Model>& model) {
                    ++calls[modality];
                    EXPECT_NE(model, working);
                    EXPECT_EQ(working->outputs().size(), 2);
                    EXPECT_EQ(model->inputs().size(), 1);
                    EXPECT_EQ(model->input().get_any_name(), "custom_values");
                    EXPECT_EQ(model->output().get_any_name(),
                              modality == "vision" ? "image_features" : "audio_features");
                    EXPECT_EQ(model->output().get_shape(), (ov::Shape{1, 2, 3}));
                    auto multiplier =
                        ov::op::v0::Constant::create(ov::element::f32, {}, {modality == "vision" ? 3.f : 5.f});
                    auto output = std::make_shared<ov::op::v1::Multiply>(model->get_results().front()->input_value(0),
                                                                         multiplier);
                    output->output(0).set_names({"custom_features"});
                    auto replacement = std::make_shared<ov::Model>(ov::OutputVector{output}, model->get_parameters());
                    replacement->set_rt_info(modality, {"custom_adapter"});
                    return ModelAdapterResult{
                        replacement,
                        named_models ? ModelMap{{"custom_" + modality, replacement}} : ModelMap{}};
                }};
            auto extension = std::make_shared<ProjectorExtension>(definition);
            frontend.add_extension(extension);
        }
        auto original = frontend.convert(frontend.load(path));
        for (const std::string modality : {"vision", "audio"}) {
            SCOPED_TRACE(modality);
            working = original->clone();
            Adapter adapter(modality == "vision" ? Adapter::Modality::VISION : Adapter::Modality::AUDIO);
            ASSERT_TRUE(adapter.run_on_model(working));
            EXPECT_EQ(calls[modality], 1);
            EXPECT_EQ(calls[modality == "vision" ? "audio" : "vision"], modality == "vision" ? 0 : 1);
            EXPECT_EQ(working->get_rt_info<std::string>({"custom_adapter"}), modality);
            if (named_models)
                EXPECT_EQ(adapter.get_vision_models().at("custom_" + modality), working);
            else
                EXPECT_TRUE(adapter.get_vision_models().empty());
            for (const auto& node : working->get_ops())
                EXPECT_FALSE(get_model_adapter(node));
            auto request = ov::Core{}.compile_model(working, "CPU").create_infer_request();
            std::fill_n(request.get_input_tensor().data<float>(), 6, 4.f);
            request.infer();
            for (size_t i = 0; i < 6; ++i)
                EXPECT_FLOAT_EQ(request.get_output_tensor().data<float>()[i], modality == "vision" ? 24.f : 40.f);
            EXPECT_NO_THROW(ov::serialize(working, path + ".xml", path + ".bin"));
        }
        EXPECT_EQ(original->outputs().size(), 2);
        EXPECT_EQ(original->input("vision.custom_values").get_shape(), (ov::Shape{1, 1, 2, 3}));
        EXPECT_EQ(original->input("audio.custom_values").get_shape(), (ov::Shape{1, 1, 2, 3}));
    }
}

TEST_F(GGUFMMProj, ExtensionReplacesOnlyOneBuiltinComponent) {
    using namespace ov::frontend::gguf;
    encoder("vision", "gemma3");
    encoder("audio", "qwen2a");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{
        "clip.vision.gemma3",
        "clip",
        "vision",
        "gemma3",
        [](GgufGraphContext& graph) {
            auto input = graph.add_input("replacement", ov::element::f32, {1, 1, 2, 3});
            return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.0f}, {"bias", 0.0f}}), {}};
        },
        {}};
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace));
    auto model = frontend.convert(frontend.load(path));
    EXPECT_EQ(model->output("vision.embeddings").get_shape(), (ov::Shape{1, 1, 2, 3}));
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "qwen2a");
    EXPECT_EQ(model->inputs().size(), 3);
    EXPECT_NO_THROW(model->input("replacement"));
    EXPECT_NO_THROW(model->input("audio.features"));
    EXPECT_NO_THROW(model->input("audio.position_ids"));
}

TEST_F(GGUFMMProj, LoadedInputRetainsProjectorRegistrationSnapshot) {
    using namespace ov::frontend::gguf;
    encoder("vision", "custom");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition definition{"custom",
                                   "clip",
                                   "vision",
                                   "custom",
                                   [](GgufGraphContext& graph) {
                                       return ProjectorResult{graph.add_input("first", ov::element::f32, {1, 1, 2, 3}),
                                                              {}};
                                   },
                                   {}};
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition));
    const auto loaded = frontend.load(path);
    definition.build = [](GgufGraphContext& graph) {
        return ProjectorResult{graph.add_input("second", ov::element::f32, {1, 1, 4, 5}), {}};
    };
    frontend.add_extension(std::make_shared<ProjectorExtension>(definition, RegistrationMode::Replace));
    EXPECT_EQ(frontend.convert(loaded)->output().get_shape(), (ov::Shape{1, 1, 2, 3}));
    EXPECT_EQ(frontend.convert(frontend.load(path))->output().get_shape(), (ov::Shape{1, 1, 4, 5}));
}

TEST(GGUFProjectorRegistry, SeparateListsPredicatesAndAmbiguity) {
    using namespace ov::frontend::gguf;
    ArchRegistry registry;
    const auto architectures = registry.supported_archs();
    const auto projectors = registry.projectors().supported_projectors().size();
    ProjectorDefinition definition{"custom",
                                   "clip",
                                   "vision",
                                   "custom",
                                   [](GgufGraphContext&) {
                                       return ProjectorResult{};
                                   },
                                   {}};
    registry.add_extension(std::make_shared<ProjectorExtension>(definition));
    EXPECT_EQ(registry.supported_archs(), architectures);
    EXPECT_EQ(registry.projectors().supported_projectors().size(), projectors + 1);
    EXPECT_EQ(ArchRegistry{}.projectors().supported_projectors().size(), projectors);
    std::unordered_map<std::string, GGUFMetaData> metadata{{"general.architecture", std::string("clip")}};
    detail::MetadataStore store{metadata};
    GgufMetadata view(store);
    ASSERT_TRUE(registry.projectors().find(view, "vision", "custom"));
    EXPECT_FALSE(registry.projectors().find(view, "audio", "custom"));
    definition.id = "conditional";
    definition.match = [](const GgufMetadata& meta) {
        return meta.has("custom.flag");
    };
    registry.add_extension(std::make_shared<ProjectorExtension>(definition));
    EXPECT_TRUE(registry.projectors().find(view, "vision", "custom"));
    metadata["custom.flag"] = std::string("present");
    EXPECT_THROW(registry.projectors().find(view, "vision", "custom"), ov::Exception);
    metadata["general.architecture"] = std::string("other");
    EXPECT_FALSE(registry.projectors().find(view, "vision", "custom"));
    definition.build = {};
    EXPECT_THROW(registry.add_extension(std::make_shared<ProjectorExtension>(definition)), ov::Exception);
}

TEST_F(GGUFMMProj, EmptyBranchIsRejected) {
    using namespace ov::frontend::gguf;
    encoder("vision", "empty");
    ASSERT_TRUE(writer.write(path));
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(ProjectorDefinition{"empty",
                                                                                    "clip",
                                                                                    "vision",
                                                                                    "empty",
                                                                                    [](GgufGraphContext&) {
                                                                                        return ProjectorResult{};
                                                                                    },
                                                                                    {}}));
    OV_EXPECT_THROW(frontend.convert(frontend.load(path)), ov::Exception, testing::HasSubstr("returned no output"));
}

TEST_F(GGUFMMProj, Gemma3CompilesAndMetadataSurvivesSerialization) {
    encoder("vision", "gemma3");
    writer.kv_u32_array("clip.test.integer_array", {2, 7, 19});
    writer.kv_str_array("clip.test.string_array", {"a,b", "", "c:d"});
    auto model = convert();
    ASSERT_EQ(model->inputs().size(), 1);
    EXPECT_EQ(model->input().get_any_name(), "vision.pixel_values");
    EXPECT_EQ(model->output().get_shape(), (ov::Shape{1, 1, 4, 6}));
    ov::serialize(model, path + ".xml", path + ".bin");
    ov::Core core;
    auto restored = core.read_model(path + ".xml");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "gemma3");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "clip.test.integer_array"}), "2,7,19");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "clip.test.string_array"}), "3:a,b0:3:c:d");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "clip.test.string_array.encoding"}),
              "length-prefixed-strings");
    auto request =
        core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    auto input = request.get_input_tensor();
    for (size_t i = 0; i < input.get_size(); ++i)
        input.data<float>()[i] = std::sin(float(i));
    request.infer();
    auto output = request.get_output_tensor();
    double energy = 0;
    for (size_t i = 0; i < output.get_size(); ++i) {
        EXPECT_TRUE(std::isfinite(output.data<float>()[i]));
        energy += std::abs(output.data<float>()[i]);
    }
    EXPECT_GT(energy, 0.01);
}

namespace {
std::shared_ptr<ov::Model> embedding_output_contract_model() {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 1, 2, 6});
    input->set_friendly_name("vision.values");
    input->output(0).set_names({"vision.values"});
    auto output = std::make_shared<ov::op::v1::Add>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {0}));
    output->output(0).set_names({"vision.embeddings"});
    auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model->set_rt_info("custom_architecture", {"gguf_architecture"});
    model->set_rt_info("custom_projector", {"gguf_mmproj", "vision.projector"});
    return model;
}
}  // namespace

TEST_F(GGUFMMProj, NamedEmbeddingOutputsSurviveIRAndOverrideLegacyHints) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    for (const bool explicit_contract : {false, true}) {
        SCOPED_TRACE(explicit_contract);
        auto model = embedding_output_contract_model();
        model->set_rt_info(explicit_contract ? "99" : "1", {"gguf_mmproj", "vision.auxiliary_count"});
        if (explicit_contract) {
            model->set_rt_info("2", {"gguf_mmproj", "vision.embedding_output_count"});
            model->set_rt_info("custom_primary", {"gguf_mmproj", "vision.embedding_output.0"});
            model->set_rt_info("custom_auxiliary", {"gguf_mmproj", "vision.embedding_output.1"});
        }
        ov::serialize(model, path + ".xml", path + ".bin");
        auto restored = ov::Core{}.read_model(path + ".xml");
        restored->get_results().front()->get_rt_info()[ov::FusedNames::get_type_info_static()] =
            ov::FusedNames("packed_vision_result");
        ASSERT_TRUE(Adapter(Adapter::Modality::VISION).run_on_model(restored));
        ASSERT_EQ(restored->outputs().size(), 2);
        EXPECT_EQ(restored->output(0).get_any_name(), explicit_contract ? "custom_primary" : "image_features");
        EXPECT_EQ(restored->output(1).get_any_name(), explicit_contract ? "custom_auxiliary" : "deepstack_features.0");
        for (const auto& result : restored->get_results()) {
            const auto found = result->get_rt_info().find(ov::FusedNames::get_type_info_static());
            ASSERT_NE(found, result->get_rt_info().end());
            const auto names = found->second.as<ov::FusedNames>().getVectorNames();
            EXPECT_NE(std::find(names.begin(), names.end(), "packed_vision_result"), names.end());
        }
        const auto split = restored->get_results().front()->input_value(0).get_node_shared_ptr();
        const auto found = split->get_rt_info().find(ov::FusedNames::get_type_info_static());
        ASSERT_NE(found, split->get_rt_info().end());
        const auto names = found->second.as<ov::FusedNames>().getVectorNames();
        EXPECT_NE(std::find(names.begin(), names.end(), "packed_vision_result"), names.end());
        auto request = ov::Core{}
                           .compile_model(restored, "CPU", ov::hint::inference_precision(ov::element::f32))
                           .create_infer_request();
        ov::Tensor values(ov::element::f32, {1, 1, 2, 6});
        for (size_t i = 0; i < values.get_size(); ++i)
            values.data<float>()[i] = float(i);
        request.set_input_tensor(values);
        request.infer();
        for (size_t output = 0; output < 2; ++output) {
            const auto actual = request.get_output_tensor(output);
            EXPECT_EQ(actual.get_shape(), (ov::Shape{1, 2, 3}));
            for (size_t token = 0; token < 2; ++token)
                for (size_t channel = 0; channel < 3; ++channel)
                    EXPECT_FLOAT_EQ(actual.data<const float>()[token * 3 + channel],
                                    values.data<const float>()[token * 6 + output * 3 + channel]);
        }
    }
}

TEST_F(GGUFMMProj, InvalidEmbeddingOutputContractPreservesOriginalGraph) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    const auto expect_rejected = [](const std::shared_ptr<ov::Model>& model) {
        const auto results = model->get_results();
        const auto parameters = model->get_parameters();
        EXPECT_THROW(Adapter(Adapter::Modality::VISION).run_on_model(model), ov::Exception);
        EXPECT_EQ(model->get_results(), results);
        EXPECT_EQ(model->get_parameters(), parameters);
    };
    for (const auto* count : {"0", "-1", "2"}) {
        SCOPED_TRACE(count);
        auto model = embedding_output_contract_model();
        model->set_rt_info(count, {"gguf_mmproj", "vision.embedding_output_count"});
        model->set_rt_info("same", {"gguf_mmproj", "vision.embedding_output.0"});
        model->set_rt_info("same", {"gguf_mmproj", "vision.embedding_output.1"});
        expect_rejected(model);
    }
    for (const std::string count : {"-1", "invalid"}) {
        SCOPED_TRACE(count);
        auto model = embedding_output_contract_model();
        model->set_rt_info(count, {"gguf_mmproj", "vision.auxiliary_count"});
        expect_rejected(model);
    }
}

TEST_F(GGUFMMProj, MixedFileHasIndependentVisionAndAudioBranches) {
    encoder("vision", "gemma3");
    encoder("audio", "qwen2a");
    auto model = convert();
    ASSERT_EQ(model->outputs().size(), 2);
    EXPECT_EQ(model->output(0).get_any_name(), "vision.embeddings");
    EXPECT_EQ(model->output(1).get_any_name(), "audio.embeddings");
    auto vision = model->clone();
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter(Adapter::Modality::VISION).run_on_model(vision);
    EXPECT_EQ(vision->inputs().size(), 1);
    EXPECT_EQ(vision->input().get_any_name(), "pixel_values");
    EXPECT_EQ(vision->output().get_shape(), (ov::Shape{1, 4, 6}));
    ov::Core core;
    auto request =
        core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    ov::Tensor pixels(ov::element::f32, {1, 3, 8, 8});
    std::fill_n(pixels.data<float>(), pixels.get_size(), 0.5f);
    request.set_tensor("vision.pixel_values", pixels);
    for (size_t frames : {8, 12}) {
        ov::Tensor features(ov::element::f32, {1, 4, 1, frames});
        std::fill_n(features.data<float>(), features.get_size(), 0.25f);
        ov::Tensor ids(ov::element::i32, {1, 1, 1, frames / 2});
        for (size_t i = 0; i < ids.get_size(); ++i)
            ids.data<int32_t>()[i] = int32_t(i);
        request.set_tensor("audio.features", features);
        request.set_tensor("audio.position_ids", ids);
        request.infer();
        EXPECT_EQ(request.get_tensor("audio.embeddings").get_shape(), (ov::Shape{1, 1, frames / 4, 6}));
    }
}

TEST_F(GGUFMMProj, VisionEncoderLayoutRejectsAudioWithoutChangingModel) {
    encoder("audio", "qwen2a");
    auto model = convert();
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::AUDIO, Adapter::Layout::VISION_ENCODERS);
    OV_EXPECT_THROW(adapter.run_on_model(model), ov::Exception, testing::HasSubstr("requires vision modality"));
    EXPECT_TRUE(adapter.get_vision_models().empty());
    EXPECT_EQ(model->output().get_any_name(), "audio.embeddings");
}

TEST_F(GGUFMMProj, VisionEncoderLayoutRejectsMissingVisionWithoutChangingModel) {
    encoder("audio", "qwen2a");
    auto model = convert();
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    OV_EXPECT_THROW(adapter.run_on_model(model), ov::Exception, testing::HasSubstr("no vision.embeddings output"));
    EXPECT_TRUE(adapter.get_vision_models().empty());
    EXPECT_EQ(model->output().get_any_name(), "audio.embeddings");
}

TEST_F(GGUFMMProj, VisionEncoderLayoutRejectsUnsupportedProjectorWithoutChangingModel) {
    auto arrays = cnpy::npz_load(
        (std::filesystem::path(ov_gguf_test::test_data_dir()) / "mmproj_accuracy" / "pixtral.npz").string());
    ov_gguf_test::TemporaryGguf fixture(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    auto model = frontend.convert(frontend.load(fixture.path));
    const auto results = model->get_results();
    const auto parameters = model->get_parameters();
    const auto nodes = model->get_ordered_ops();
    const auto input_names = model->input(0).get_names();
    const auto output_names = model->output().get_names();
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    OV_EXPECT_THROW(adapter.run_on_model(model), ov::Exception, testing::HasSubstr("no GenAI vision layout"));
    EXPECT_TRUE(adapter.get_vision_models().empty());
    EXPECT_EQ(model->get_results(), results);
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(model->get_ordered_ops(), nodes);
    EXPECT_EQ(model->input(0).get_names(), input_names);
    EXPECT_EQ(model->output().get_names(), output_names);
    EXPECT_NO_THROW(Adapter(Adapter::Modality::VISION).run_on_model(model));
    EXPECT_EQ(model->output().get_any_name(), "image_features");
}

std::shared_ptr<ov::Model> vision_fixture(const std::string& name) {
    auto arrays = cnpy::npz_load(
        (std::filesystem::path(ov_gguf_test::test_data_dir()) / "mmproj_accuracy" / (name + ".npz")).string());
    ov_gguf_test::TemporaryGguf fixture(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    return frontend.convert(frontend.load(fixture.path));
}

void expect_adaptation_rejection_preserves_model(const std::shared_ptr<ov::Model>& model,
                                                 ov::frontend::gguf::pass::AdaptMmprojToGenAI& adapter,
                                                 const std::string& requirement) {
    const auto results = model->get_results();
    const auto parameters = model->get_parameters();
    const auto nodes = model->get_ordered_ops();
    std::vector<ov::OutputVector> inputs;
    std::vector<std::string> names;
    std::vector<std::unordered_set<std::string>> tensor_names;
    for (const auto& node : nodes) {
        inputs.push_back(node->input_values());
        names.push_back(node->get_friendly_name());
        for (const auto& output : node->outputs())
            tensor_names.push_back(output.get_names());
    }
    OV_EXPECT_THROW(adapter.run_on_model(model), ov::Exception, testing::HasSubstr(requirement));
    EXPECT_TRUE(adapter.get_vision_models().empty());
    EXPECT_EQ(model->get_results(), results);
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(model->get_ordered_ops(), nodes);
    size_t output_index = 0;
    for (size_t i = 0; i < nodes.size(); ++i) {
        EXPECT_EQ(nodes[i]->input_values(), inputs[i]);
        EXPECT_EQ(nodes[i]->get_friendly_name(), names[i]);
        for (const auto& output : nodes[i]->outputs())
            EXPECT_EQ(output.get_names(), tensor_names[output_index++]);
    }
}

void expect_layout_rejection_preserves_model(const std::shared_ptr<ov::Model>& model, const std::string& requirement) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    expect_adaptation_rejection_preserves_model(model, adapter, requirement);
    EXPECT_NO_THROW(Adapter(Adapter::Modality::VISION).run_on_model(model));
    EXPECT_EQ(model->output(0).get_any_name(), "image_features");
}

TEST_F(GGUFMMProj, VisionEncoderLayoutRestoresLegacySerializedRecipes) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    for (const std::string projector : {"gemma3", "gemma4v", "gemma4uv", "muse-glimmer", "qwen3vl_merger", "lfm2"}) {
        SCOPED_TRACE(projector);
        auto source = vision_fixture(projector);
        auto current = source->clone();
        Adapter current_adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        ASSERT_TRUE(current_adapter.run_on_model(current));
        source->get_rt_info()["gguf_mmproj"].as<ov::AnyMap>().erase("vision.genai_layout");
        ov::serialize(source, path + ".xml", path + ".bin");
        auto restored = ov::Core{}.read_model(path + ".xml");
        ASSERT_FALSE(restored->has_rt_info({"gguf_mmproj", "vision.genai_layout"}));
        ASSERT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), projector);
        Adapter legacy_adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        ASSERT_TRUE(legacy_adapter.run_on_model(restored));
        const auto& current_models = current_adapter.get_vision_models();
        const auto& legacy_models = legacy_adapter.get_vision_models();
        ASSERT_EQ(legacy_models.size(), current_models.size());
        for (const auto& [name, expected] : current_models) {
            ASSERT_TRUE(legacy_models.count(name));
            const auto& actual = legacy_models.at(name);
            ASSERT_EQ(actual->inputs().size(), expected->inputs().size());
            ASSERT_EQ(actual->outputs().size(), expected->outputs().size());
            for (size_t i = 0; i < actual->inputs().size(); ++i) {
                EXPECT_EQ(actual->input(i).get_names(), expected->input(i).get_names());
                EXPECT_EQ(actual->input(i).get_partial_shape(), expected->input(i).get_partial_shape());
                EXPECT_EQ(actual->input(i).get_element_type(), expected->input(i).get_element_type());
            }
            for (size_t i = 0; i < actual->outputs().size(); ++i) {
                EXPECT_EQ(actual->output(i).get_names(), expected->output(i).get_names());
                EXPECT_EQ(actual->output(i).get_partial_shape(), expected->output(i).get_partial_shape());
                EXPECT_EQ(actual->output(i).get_element_type(), expected->output(i).get_element_type());
            }
        }
    }
}

TEST_F(GGUFMMProj, ExplicitVisionLayoutOverridesLegacyProjectorRecipe) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    auto source = vision_fixture("gemma4v");
    source->set_rt_info(std::string("image"), {"gguf_mmproj", "vision.genai_layout"});
    source->get_rt_info()["gguf_mmproj"].as<ov::AnyMap>().erase("vision.patch_size");
    ov::serialize(source, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    ASSERT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "vision.genai_layout"}), "image");
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    ASSERT_TRUE(adapter.run_on_model(restored));
    ASSERT_EQ(adapter.get_vision_models().size(), 1);
    EXPECT_EQ(adapter.get_vision_models().at("vision_embeddings"), restored);
    ASSERT_EQ(restored->inputs().size(), source->inputs().size());
    for (size_t i = 0; i < restored->inputs().size(); ++i) {
        EXPECT_EQ(restored->input(i).get_any_name(), source->input(i).get_any_name().substr(7));
        EXPECT_EQ(restored->input(i).get_partial_shape(), source->input(i).get_partial_shape());
        EXPECT_EQ(restored->input(i).get_element_type(), source->input(i).get_element_type());
    }
    EXPECT_EQ(restored->output().get_any_name(), "image_features");
}

TEST_F(GGUFMMProj, ExplicitUnsupportedVisionLayoutRejectsLegacyProjectorRecipe) {
    encoder("vision", "gemma3");
    auto source = convert();
    for (const std::string layout : {"unsupported", "invalid", ""}) {
        SCOPED_TRACE(layout);
        auto model = source->clone();
        model->set_rt_info(layout, {"gguf_mmproj", "vision.genai_layout"});
        expect_layout_rejection_preserves_model(model, "no GenAI vision layout for mmproj contract");
    }
}

TEST_F(GGUFMMProj, LegacyVisionLayoutRejectsUnknownOrMissingProjector) {
    encoder("vision", "gemma3");
    auto source = convert();
    source->get_rt_info()["gguf_mmproj"].as<ov::AnyMap>().erase("vision.genai_layout");
    for (const std::string projector : {"custom", ""}) {
        SCOPED_TRACE(projector);
        auto model = source->clone();
        if (projector.empty())
            model->get_rt_info()["gguf_mmproj"].as<ov::AnyMap>().erase("vision.projector");
        else
            model->set_rt_info(projector, {"gguf_mmproj", "vision.projector"});
        expect_layout_rejection_preserves_model(model, "no GenAI vision layout");
    }
}

TEST_F(GGUFMMProj, ProjectorCallbackFailuresPreserveTheOriginalGraph) {
    using namespace ov::frontend::gguf;
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "custom-failure");
    ASSERT_TRUE(writer.write(path));
    for (const int failure : {0, 1, 2, 3, 4}) {
        SCOPED_TRACE(failure);
        ProjectorDefinition definition{
            "clip.vision.custom-failure",
            "clip",
            "vision",
            "custom-failure",
            [](GgufGraphContext& graph) {
                return ProjectorResult{graph.add_input("vision.source", ov::element::f32, {1, 1, 2, 3}), {}};
            },
            {},
            {},
            [failure](const std::shared_ptr<ov::Model>& model) -> ModelAdapterResult {
                model->get_parameters().front()->set_friendly_name("rewired_clone");
                if (failure == 0)
                    OPENVINO_THROW("custom callback failure");
                if (failure == 1)
                    return {};
                if (failure == 2)
                    return {model, {{"primary", model}, {"invalid", nullptr}}};
                if (failure == 4)
                    return {model, {}};
                auto output = ov::op::v0::Constant::create(ov::element::f32, {}, {1.f});
                auto result = std::make_shared<ov::op::v0::Result>(output);
                auto other = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{});
                return {model, {{"other", other}}};
            }};
        FrontEnd frontend;
        auto extension = std::make_shared<ProjectorExtension>(definition);
        frontend.add_extension(extension);
        auto model = frontend.convert(frontend.load(path));
        using Adapter = pass::AdaptMmprojToGenAI;
        Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        expect_adaptation_rejection_preserves_model(model,
                                                    adapter,
                                                    failure == 0                   ? "custom callback failure"
                                                    : failure == 1 || failure == 4 ? "returned no models"
                                                    : failure == 2                 ? "invalid model"
                                                                                   : "omitted its primary model");
    }
}

TEST_F(GGUFMMProj, EmbeddingsCallbackFailuresPreserveBothModalities) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    for (const std::string modality : {"vision", "audio"}) {
        SCOPED_TRACE(modality);
        writer.kv_bool("clip.has_" + modality + "_encoder", true);
        writer.kv_str("clip." + modality + ".projector_type", "custom-failure");
    }
    ASSERT_TRUE(writer.write(path));
    for (const std::string modality : {"vision", "audio"}) {
        SCOPED_TRACE(modality);
        for (const int failure : {0, 1, 2, 3, 4, 5, 6}) {
            SCOPED_TRACE(failure);
            FrontEnd frontend;
            for (const std::string branch : {"vision", "audio"}) {
                ProjectorDefinition definition{
                    "clip." + branch + ".custom-failure",
                    "clip",
                    branch,
                    "custom-failure",
                    [branch](GgufGraphContext& graph) {
                        return ProjectorResult{graph.add_input(branch + ".source", ov::element::f32, {1, 1, 2, 3}), {}};
                    },
                    {},
                    {},
                    [failure](const std::shared_ptr<ov::Model>& model) -> ModelAdapterResult {
                        model->get_parameters().front()->set_friendly_name("rewired_clone");
                        if (failure == 0)
                            OPENVINO_THROW("custom callback failure");
                        if (failure == 1)
                            return {};
                        if (failure == 2)
                            return {model, {{"primary", model}, {"invalid", nullptr}}};
                        if (failure == 3)
                            return {model, {{"", model}}};
                        auto other = model->clone();
                        if (failure == 4)
                            return {model, {{"other", other}}};
                        auto invalid = failure == 5 ? model : other;
                        auto result = invalid->get_results().front();
                        auto bias = ov::op::v0::Constant::create(ov::element::f32, {1, 2, 3}, {1.f});
                        auto output = std::make_shared<ov::op::v1::Add>(result->input_value(0), bias);
                        result->input(0).replace_source_output(output);
                        invalid->get_parameters().front()->set_partial_shape({1, 1, 2, 5});
                        return {model, failure == 5 ? ModelMap{} : ModelMap{{"primary", model}, {"other", other}}};
                    }};
                auto extension = std::make_shared<ProjectorExtension>(definition);
                frontend.add_extension(extension);
            }
            auto model = frontend.convert(frontend.load(path));
            Adapter adapter(modality == "vision" ? Adapter::Modality::VISION : Adapter::Modality::AUDIO);
            expect_adaptation_rejection_preserves_model(model,
                                                        adapter,
                                                        failure == 0                   ? "custom callback failure"
                                                        : failure == 1                 ? "returned no models"
                                                        : failure == 2 || failure == 3 ? "invalid model"
                                                        : failure == 4                 ? "omitted its primary model"
                                                                       : "Argument shapes are inconsistent");
        }
    }
}

class GGUFMMProjLayoutMetadata : public ::testing::TestWithParam<std::pair<std::string, std::string>> {};

TEST_P(GGUFMMProjLayoutMetadata, RejectsInvalidMetadataWithoutChangingModel) {
    const auto& [fixture, key] = GetParam();
    auto source = vision_fixture(fixture);
    for (const std::string value : {"missing",
                                    "wrong_type",
                                    "",
                                    "invalid",
                                    "2trailing",
                                    "0",
                                    "-1",
                                    "9223372036854775808",
                                    "9223372036854775807"}) {
        SCOPED_TRACE(key + "=" + value);
        auto model = source->clone();
        if (value == "missing")
            model->get_rt_info()["gguf_mmproj"].as<ov::AnyMap>().erase(key);
        else if (value == "wrong_type")
            model->set_rt_info(2, {"gguf_mmproj", key});
        else
            model->set_rt_info(value, {"gguf_mmproj", key});
        expect_layout_rejection_preserves_model(model, key);
    }
}

INSTANTIATE_TEST_SUITE_P(VisionEncoders,
                         GGUFMMProjLayoutMetadata,
                         ::testing::Values(std::make_pair("gemma4v", "vision.patch_size"),
                                           std::make_pair("gemma4uv", "vision.patch_size"),
                                           std::make_pair("muse-glimmer", "vision.patch_size"),
                                           std::make_pair("muse-glimmer", "vision.window_size"),
                                           std::make_pair("muse-glimmer", "vision.merge"),
                                           std::make_pair("muse-glimmer-1.5", "vision.patch_size"),
                                           std::make_pair("muse-glimmer-1.5", "vision.window_size"),
                                           std::make_pair("muse-glimmer-1.5", "vision.merge"),
                                           std::make_pair("qwen3vl_merger", "clip.vision.embedding_length"),
                                           std::make_pair("qwen3vl_merger", "clip.vision.attention.head_count")));

TEST(GGUFMMProjLayout, DeclaredAuxiliaryOutputsSurviveSplitMergerAndIR) {
    using namespace ov::frontend::gguf;
    using Adapter = pass::AdaptMmprojToGenAI;
    for (const bool deepstack : {false, true}) {
        SCOPED_TRACE(deepstack);
        auto model = vision_fixture("qwen3vl_merger");
        auto lengths = ov::op::v0::Constant::create(ov::element::i32, {1}, {2});
        lengths->output(0).set_names({"vision.lengths"});
        model->add_results({std::make_shared<ov::op::v0::Result>(lengths)});
        auto contract = read_model_contract(model);
        contract.component_groups["vision"] = {"encoder", {{"encoder", {{"vision.embeddings", "vision.lengths"}, ""}}}};
        write_model_contract(model, contract);
        model->set_rt_info(std::string(deepstack ? "1" : "0"), {"gguf_mmproj", "vision.auxiliary_count"});
        model->set_rt_info(std::string(deepstack ? "2" : "1"), {"gguf_mmproj", "vision.embedding_output_count"});
        Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        ASSERT_TRUE(adapter.run_on_model(model));
        ASSERT_EQ(model->get_results().size(), deepstack ? 3 : 2);
        EXPECT_NO_THROW(model->output("vision.lengths"));
        if (deepstack) {
            EXPECT_NO_THROW(model->output("deepstack_feature_lists"));
        }
        auto restored = ov_gguf_test::reload_ir_model(model);
        EXPECT_NO_THROW(restored->output("vision.lengths"));
        auto compiled = ov::Core{}.compile_model(restored, "CPU");
        EXPECT_NO_THROW(compiled.output("vision.lengths"));
    }
}

TEST(GGUFMMProjLayout, RejectsMissingQwenWeightsWithoutChangingModel) {
    auto source = vision_fixture("qwen3vl_merger");
    for (const std::string tensor :
         {"v.patch_embd.weight", "v.patch_embd.weight.1", "v.position_embd.weight", "v.blk.0.ln1.weight"}) {
        SCOPED_TRACE(tensor);
        auto model = source->clone();
        bool found = false;
        for (const auto& node : model->get_ordered_ops()) {
            if (node->get_friendly_name() == tensor + "_" + tensor) {
                node->set_friendly_name("unavailable_weight");
                found = true;
            }
        }
        ASSERT_TRUE(found);
        expect_layout_rejection_preserves_model(model, tensor);
    }
}

TEST(GGUFMMProjLayout, RejectsMissingQwenInputWithoutChangingModel) {
    auto model = vision_fixture("qwen3vl_merger");
    bool found = false;
    for (const auto& input : model->get_parameters()) {
        if (input->get_friendly_name() == "vision.position_ids") {
            input->set_friendly_name("unavailable_input");
            found = true;
        }
    }
    ASSERT_TRUE(found);
    expect_layout_rejection_preserves_model(model, "position_ids");
}

TEST(GGUFMMProjLayout, QwenPreservesLayerNormAndResidualWithEitherWeightInput) {
    for (const bool swap_inputs : {false, true}) {
        SCOPED_TRACE(swap_inputs);
        auto model = vision_fixture("qwen3vl_merger");
        for (const auto& node : model->get_ordered_ops()) {
            if (node->get_friendly_name() != "v.blk.0.ln1.weight_v.blk.0.ln1.weight")
                continue;
            auto scale = node->output(0).get_target_inputs().begin()->get_node();
            if (swap_inputs) {
                const auto inputs = scale->input_values();
                scale->input(0).replace_source_output(inputs[1]);
                scale->input(1).replace_source_output(inputs[0]);
            }
        }
        using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
        Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
        ASSERT_TRUE(adapter.run_on_model(model));
        auto hidden = model->input("hidden_states");
        const auto hidden_consumers = hidden.get_target_inputs();
        ASSERT_EQ(hidden_consumers.size(), 1);
        const auto activation = hidden_consumers.begin()->get_node();
        ASSERT_TRUE(ov::is_type<ov::op::v0::Unsqueeze>(activation));
        bool normalized = false, residual = false;
        for (const auto& input : activation->output(0).get_target_inputs()) {
            normalized |= ov::is_type<ov::op::v6::MVN>(input.get_node());
            residual |= ov::is_type<ov::op::v1::Add>(input.get_node());
        }
        EXPECT_TRUE(normalized);
        EXPECT_TRUE(residual);
    }
}

TEST(GGUFMMProjLayout, RejectsUnexpectedQwenNormalizationWithoutChangingModel) {
    for (const bool extra_weight_consumer : {false, true}) {
        SCOPED_TRACE(extra_weight_consumer);
        auto model = vision_fixture("qwen3vl_merger");
        for (const auto& node : model->get_ordered_ops()) {
            if (node->get_friendly_name() != "v.blk.0.ln1.weight_v.blk.0.ln1.weight")
                continue;
            const auto weight = node->output(0);
            auto scale = weight.get_target_inputs().begin()->get_node();
            const size_t activation_index = scale->input_value(0) == weight ? 1 : 0;
            const auto normalized = scale->input_value(activation_index);
            if (extra_weight_consumer)
                scale->input(activation_index)
                    .replace_source_output(std::make_shared<ov::op::v1::Add>(normalized, weight));
            else
                scale->input(activation_index).replace_source_output(normalized.get_node()->input_value(0));
        }
        expect_layout_rejection_preserves_model(model, extra_weight_consumer ? "one consumer" : "LayerNorm");
    }
}

TEST_F(GGUFMMProj, UnsupportedSecondModalityIsSkippedAndRecorded) {
    encoder("vision", "gemma3");
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "unsupported_audio");
    auto model = convert();
    ASSERT_EQ(model->outputs().size(), 1);
    EXPECT_EQ(model->output().get_any_name(), "vision.embeddings");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "gemma3");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "unsupported_audio");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.supported"}), "false");
    const auto components = ov::frontend::gguf::adapt_to_genai(model);
    ASSERT_EQ(components.size(), 1);
    EXPECT_EQ(components.count("vision_embeddings"), 1);
}

TEST_F(GGUFMMProj, FileWithoutSupportedProjectorIsRejected) {
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "unsupported_vision");
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "unsupported_audio");
    OV_EXPECT_THROW(convert(),
                    ov::Exception,
                    testing::AllOf(testing::HasSubstr("vision 'unsupported_vision'"),
                                   testing::HasSubstr("audio 'unsupported_audio'")));

    writer.kv_bool("clip.has_gen_audio_encoder", true);
    writer.kv_str("clip.gen.audio.projector_type", "unknown_gen");
    OV_EXPECT_THROW(convert(),
                    ov::Exception,
                    testing::AllOf(testing::HasSubstr("unsupported generated audio projector 'unknown_gen'"),
                                   testing::HasSubstr("vision 'unsupported_vision'"),
                                   testing::HasSubstr("audio 'unsupported_audio'")));
}

TEST_F(GGUFMMProj, UnmatchedProjectorIsSkippedAndFailingProjectorIsFatal) {
    using namespace ov::frontend::gguf;
    writer.kv_bool("clip.has_vision_encoder", true);
    writer.kv_str("clip.vision.projector_type", "custom-vision");
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "custom-audio");
    ASSERT_TRUE(writer.write(path));
    ProjectorDefinition vision{"clip.vision.custom",
                               "clip",
                               "vision",
                               "custom-vision",
                               [](GgufGraphContext&) -> ProjectorResult {
                                   OPENVINO_THROW("malformed vision projector");
                               },
                               [](const GgufMetadata&) {
                                   return false;
                               }};
    const ProjectorDefinition audio{
        "clip.audio.custom",
        "clip",
        "audio",
        "custom-audio",
        [](GgufGraphContext& graph) {
            auto input = graph.add_input("audio.custom", ov::element::f32, {1, 1, 2, 3});
            return ProjectorResult{graph.node("GGML_OP_SCALE", {input}, 0, {{"scale", 2.0f}, {"bias", 0.0f}}), {}};
        },
        {}};
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(vision));
    frontend.add_extension(std::make_shared<ProjectorExtension>(audio));
    auto model = frontend.convert(frontend.load(path));
    ASSERT_EQ(model->outputs().size(), 1);
    EXPECT_EQ(model->output().get_any_name(), "audio.embeddings");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.supported"}), "false");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    for (const auto& source : {model, restored}) {
        const auto components = adapt_to_genai(source->clone());
        ASSERT_EQ(components.size(), 1);
        EXPECT_EQ(components.count("audio_embeddings"), 1);
        EXPECT_EQ(components.count("vision_embeddings"), 0);
    }

    vision.match = {};
    FrontEnd failing;
    failing.add_extension(std::make_shared<ProjectorExtension>(vision));
    failing.add_extension(std::make_shared<ProjectorExtension>(audio));
    OV_EXPECT_THROW(failing.convert(failing.load(path)),
                    ov::Exception,
                    testing::HasSubstr("malformed vision projector"));
}

TEST_F(GGUFMMProj, Gemma3nCombinedFileBuildsVisionAndRecordsUnsupportedAudio) {
    gemma3n_vision();
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "gemma3na");
    auto model = convert();
    ASSERT_EQ(model->inputs().size(), 1);
    ASSERT_EQ(model->outputs().size(), 1);
    EXPECT_EQ(model->input().get_any_name(), "vision.pixel_values");
    EXPECT_EQ(model->output().get_any_name(), "vision.embeddings");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "gemma3nv");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "gemma3na");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.supported"}), "false");
    ov::serialize(model, path + ".xml", path + ".bin");
    auto restored = ov::Core{}.read_model(path + ".xml");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "gemma3na");
    EXPECT_EQ(restored->get_rt_info<std::string>({"gguf_mmproj", "audio.supported"}), "false");
    for (const auto& source : {model, restored}) {
        const auto components = ov::frontend::gguf::adapt_to_genai(source->clone());
        ASSERT_EQ(components.size(), 1);
        EXPECT_EQ(components.count("vision_embeddings"), 1);
        EXPECT_EQ(components.count("audio_embeddings"), 0);
    }
}

TEST_F(GGUFMMProj, Gemma3nAudioExtensionTakesPrecedenceOverVisionFallback) {
    using namespace ov::frontend::gguf;
    gemma3n_vision();
    writer.kv_bool("clip.has_audio_encoder", true);
    writer.kv_str("clip.audio.projector_type", "gemma3na");
    ASSERT_TRUE(writer.write(path));
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ProjectorExtension>(
        ProjectorDefinition{"clip.audio.gemma3na.custom",
                            "clip",
                            "audio",
                            "gemma3na",
                            [](GgufGraphContext& graph) {
                                return ProjectorResult{graph.add_input("audio.custom", ov::element::f32, {1, 1, 2, 6}),
                                                       {{"audio.merge", "1"}}};
                            },
                            {}}));
    auto model = frontend.convert(frontend.load(path));
    ASSERT_EQ(model->inputs().size(), 2);
    ASSERT_EQ(model->outputs().size(), 2);
    EXPECT_NO_THROW(model->input("audio.custom"));
    EXPECT_NO_THROW(model->output("audio.embeddings"));
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "gemma3na");
    EXPECT_FALSE(model->has_rt_info({"gguf_mmproj", "audio.supported"}));
}

TEST_F(GGUFMMProj, LegacyGlobalProjectorTakesPrecedence) {
    encoder("vision", "unused_modality_key");
    writer.kv_str("clip.projector_type", "gemma3");
    EXPECT_NO_THROW(convert());
}

TEST_F(GGUFMMProj, LegacyEncoderIgnoresUnrelatedGenerationMetadata) {
    encoder("vision", "gemma3");
    writer.kv_bool("clip.has_gen_audio_encoder", true);
    writer.kv_str("clip.gen.audio.projector_type", "lfm2a_gen");
    const auto model = convert();
    ASSERT_EQ(model->outputs().size(), 1);
    EXPECT_EQ(model->output().get_any_name(), "vision.embeddings");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "gemma3");
}

// Legacy Qwen2.5 Omni files name one global projector for both encoders.
TEST_F(GGUFMMProj, Qwen25OmniResolvesProjectorPerModality) {
    encoder("vision", "unused_modality_key");
    encoder("audio", "unused_modality_key");
    writer.kv_str("clip.projector_type", "qwen2.5o");
    writer.kv_u32("clip.vision.spatial_merge_size", 2);
    writer.kv_u32("clip.vision.n_wa_pattern", 2);
    weight("v.patch_embd.weight.1", {2, 2, 3, 8});
    weight("mm.0.weight", {32, 12});
    weight("mm.0.bias", {12});
    weight("mm.2.weight", {12, 6});
    weight("mm.2.bias", {6});
    auto model = convert();
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"}), "qwen2.5vl_merger");
    EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "audio.projector"}), "qwen2a");
    ASSERT_EQ(model->outputs().size(), 2);
    for (const auto* name : {"vision.attention_mask", "vision.output_indices", "audio.features"}) {
        const auto inputs = model->inputs();
        EXPECT_TRUE(std::any_of(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
            return input.get_names().count(name);
        })) << name;
    }
}

TEST_F(GGUFMMProj, MuseGlimmerFramePairFollowsSecondPatchSlab) {
    const auto build = [&](const std::string& projector,
                           bool second_slab,
                           const std::vector<uint64_t>& slab = {2, 2, 3, 8}) {
        writer = ov_gguf_test::GgufWriter{};
        writer.kv_str("general.architecture", "clip");
        writer.kv_bool("clip.use_gelu", true);
        encoder("vision", projector);
        if (second_slab)
            weight("v.patch_embd.weight.1", slab);
        weight("mm.0.weight", {32, 10});
        weight("mm.1.weight", {10, 10});
        weight("mm.2.weight", {10, 6});
        return convert();
    };
    const auto has_input = [](const std::shared_ptr<ov::Model>& model, const std::string& name) {
        const auto& inputs = model->inputs();
        return std::any_of(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
            return input.get_names().count(name) != 0;
        });
    };
    const auto additions = [](const std::shared_ptr<ov::Model>& model) {
        const auto ops = model->get_ops();
        return std::count_if(ops.begin(), ops.end(), [](const std::shared_ptr<ov::Node>& node) {
            return ov::is_type<ov::op::v1::Add>(node);
        });
    };

    const auto folded = build("muse-glimmer", false);
    EXPECT_FALSE(has_input(folded, "vision.pixel_values_1"));
    EXPECT_FALSE(has_input(folded, "vision.pool_indices"));

    // The frame pair replaces the patch bias: one Add for the second slab, none for the bias.
    const auto pair = build("muse-glimmer", true);
    EXPECT_TRUE(has_input(pair, "vision.pixel_values_1"));
    EXPECT_FALSE(has_input(pair, "vision.pool_indices"));
    EXPECT_EQ(additions(pair), additions(folded));

    const auto pooled = build("muse-glimmer-1.5", true);
    EXPECT_TRUE(has_input(pooled, "vision.pixel_values_1"));
    EXPECT_TRUE(has_input(pooled, "vision.pool_indices"));
    EXPECT_EQ(additions(pooled), additions(folded));

    // Only the 1.5 encoder exceeds the f16 range, so only its activations are kept in f32.
    const auto unprotected = [](const std::shared_ptr<ov::Model>& model) {
        std::unordered_set<const ov::Node*> dependent;
        size_t activations = 0, missing = 0;
        for (const auto& node : model->get_ordered_ops()) {
            bool depends = ov::is_type<ov::op::v0::Parameter>(node);
            for (const auto& input : node->input_values())
                depends = depends || dependent.count(input.get_node());
            if (!depends)
                continue;
            dependent.insert(node.get());
            if (ov::is_type<ov::op::v0::Parameter>(node) || ov::is_type<ov::op::v0::Result>(node) ||
                !node->get_output_element_type(0).is_real())
                continue;
            ++activations;
            missing += !ov::is_conversion_disabled(node, ov::element::f16);
        }
        EXPECT_GT(activations, 0u);
        return missing;
    };
    const std::vector<std::string> precision_key{"gguf_mmproj", "vision.activation_precision"};
    EXPECT_FALSE(pair->has_rt_info(precision_key));
    EXPECT_GT(unprotected(pair), 0u);
    ASSERT_TRUE(pooled->has_rt_info(precision_key));
    EXPECT_EQ(pooled->get_rt_info<std::string>(precision_key), "f32");
    EXPECT_EQ(unprotected(pooled), 0u);
    for (const auto& [name, adapted] : ov::frontend::gguf::adapt_to_genai(pooled))
        EXPECT_EQ(unprotected(adapted), 0u) << name;

    OV_EXPECT_THROW(build("muse-glimmer-1.5", false), ov::Exception, testing::HasSubstr("v.patch_embd.weight.1"));

    // A second slab of another shape would broadcast or fail at inference.
    for (const std::vector<uint64_t>& slab : {std::vector<uint64_t>{2, 2, 3, 1}, {1, 1, 3, 8}, {2, 2, 1, 8}}) {
        for (const std::string projector : {"muse-glimmer", "muse-glimmer-1.5"}) {
            OV_EXPECT_THROW(build(projector, true, slab),
                            ov::Exception,
                            testing::HasSubstr("must have the shape of v.patch_embd.weight"));
        }
    }
}

TEST_F(GGUFMMProj, ResamplerRejectsUnknownVersion) {
    encoder("vision", "resampler");
    writer.kv_u32("clip.minicpmv_version", 999);
    OV_EXPECT_THROW(convert(), ov::Exception, testing::HasSubstr("resampler' version 999"));
}

TEST_F(GGUFMMProj, ResamplerRejectsInconsistentQueries) {
    encoder("vision", "resampler");
    writer.kv_u32("clip.minicpmv_query_num", 3);
    weight("resampler.query", {256, 2});
    OV_EXPECT_THROW(convert(), ov::Exception, testing::HasSubstr("query tensor matching query_count"));
}

TEST_F(GGUFMMProj, ResamplerRequiresQueryNormalization) {
    encoder("vision", "resampler");
    weight("resampler.query", {256, 96});
    OV_EXPECT_THROW(convert(), ov::Exception, testing::HasSubstr("resampler.ln_q.weight"));
}

TEST_F(GGUFMMProj, ResamplerLegacyFFNNamesPreserveEmbeddingsAndBiases) {
    std::vector<float> unbiased;
    for (const bool biases : {false, true}) {
        std::vector<float> canonical;
        for (const bool legacy_names : {false, true}) {
            SCOPED_TRACE(biases);
            SCOPED_TRACE(legacy_names);
            writer = ov_gguf_test::GgufWriter{};
            writer.kv_str("general.architecture", "clip");
            writer.kv_bool("clip.use_gelu", true);
            encoder("vision", "resampler", 16, legacy_names);
            if (biases) {
                weight(std::string("v.blk.0.ffn_") + (legacy_names ? "down" : "up") + ".bias", {12});
                weight(std::string("v.blk.0.ffn_") + (legacy_names ? "up" : "down") + ".bias", {8});
            }
            add_resampler_weights();
            const auto values = infer_resampler(convert());
            if (!legacy_names) {
                canonical = values;
            } else {
                ASSERT_EQ(canonical.size(), values.size());
                for (size_t i = 0; i < canonical.size(); ++i)
                    EXPECT_NEAR(values[i], canonical[i], 1e-5f) << i;
            }
        }
        if (!biases) {
            unbiased = canonical;
        } else {
            float difference = 0.f;
            for (size_t i = 0; i < canonical.size(); ++i)
                difference = std::max(difference, std::abs(canonical[i] - unbiased[i]));
            EXPECT_GT(difference, 1e-6f);
        }
    }
}

TEST_F(GGUFMMProj, ResamplerSquareFFNPreservesCanonicalOrder) {
    std::vector<std::vector<float>> outputs;
    for (int bias = 0; bias < 3; ++bias) {
        SCOPED_TRACE(bias);
        writer = ov_gguf_test::GgufWriter{};
        writer.kv_str("general.architecture", "clip");
        writer.kv_bool("clip.use_gelu", true);
        encoder("vision", "resampler", 16, false, 8, true);
        if (bias != 0)
            writer.tensor(std::string("v.blk.0.ffn_") + (bias == 1 ? "up" : "down") + ".bias",
                          {8},
                          {1.f, -1.f, .75f, -.75f, .5f, -.5f, .25f, -.25f});
        add_resampler_weights();
        outputs.push_back(infer_resampler(convert()));
    }
    ASSERT_EQ(outputs[0].size(), outputs[1].size());
    ASSERT_EQ(outputs[0].size(), outputs[2].size());
    float difference = 0.f;
    for (size_t i = 0; i < outputs[0].size(); ++i) {
        EXPECT_NEAR(outputs[0][i], outputs[1][i], 1e-5f) << i;
        difference = std::max(difference, std::abs(outputs[0][i] - outputs[2][i]));
    }
    EXPECT_GT(difference, 1e-6f);
}

class GGUFMMProjAccuracy : public ::testing::TestWithParam<const char*> {
protected:
    cnpy::npz_t arrays;
    std::shared_ptr<ov::Model> model;
    ov::Core core;
    std::unique_ptr<ov_gguf_test::TemporaryGguf> model_file;

    const cnpy::NpyArray& array(const std::string& name) const {
        return ov_gguf_test::npz_array(arrays, name);
    }
    void SetUp() override {
        arrays = cnpy::npz_load((std::filesystem::path(ov_gguf_test::test_data_dir()) / "mmproj_accuracy" /
                                 (std::string(GetParam()) + ".npz"))
                                    .string());
        model_file = std::make_unique<ov_gguf_test::TemporaryGguf>(array("model"));
        ov::frontend::gguf::FrontEnd frontend;
        model = frontend.convert(frontend.load(model_file->path));
    }
    ov::InferRequest compile(const std::shared_ptr<ov::Model>& current) {
        return core
            .compile_model(current,
                           "CPU",
                           ov::hint::inference_precision(ov::element::f32),
                           ov::hint::dynamic_quantization_group_size(0),
                           ov::inference_num_threads(2))
            .create_infer_request();
    }
    ov::Tensor tensor(const std::string& name, ov::element::Type type) const {
        const auto& values = array(name);
        ov::Tensor result(type, values.shape);
        OPENVINO_ASSERT(result.get_byte_size() == values.num_vals * values.word_size,
                        "Reference tensor type mismatch: ",
                        name);
        std::memcpy(result.data(), values.data<char>(), result.get_byte_size());
        return result;
    }
};

TEST_F(GGUFMMProj, Qwen3TTSMatchesCPUAndResetsStreamingState) {
    const auto arrays = cnpy::npz_load(
        (std::filesystem::path(ov_gguf_test::test_data_dir()) / "mmproj_accuracy/qwen3tts_gen.npz").string());
    const auto array = [&](const std::string& name) -> const cnpy::NpyArray& {
        return ov_gguf_test::npz_array(arrays, name);
    };
    ov_gguf_test::TemporaryGguf file(array("model"));
    ov::frontend::gguf::FrontEnd frontend;
    auto full = frontend.convert(frontend.load(file.path));
    const auto components = ov::frontend::gguf::adapt_to_genai(full);
    ASSERT_EQ(components.size(), 2);
    const auto component = [&](bool waveform) {
        const auto& model = components.at(waveform ? "audio_generation_codec" : "audio_generation_predictor");
        return ov::Core{}
            .compile_model(model,
                           "CPU",
                           ov::hint::inference_precision(ov::element::f32),
                           ov::hint::dynamic_quantization_group_size(0),
                           ov::inference_num_threads(2))
            .create_infer_request();
    };
    const auto tensor = [&](const std::string& name, ov::element::Type type) {
        const auto& values = array(name);
        ov::Tensor output(type, values.shape);
        std::memcpy(output.data(), values.data<char>(), output.get_byte_size());
        return output;
    };
    const auto compare = [&](const ov::Tensor& actual, const std::string& name) {
        const auto& expected = array(name);
        ASSERT_EQ(actual.get_size(), expected.num_vals);
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(actual.data<const float>(), expected.data<float>(), actual.get_size()),
            1e-5);
    };
    auto predictor = component(false);
    predictor.set_tensor("gen_audio.hidden_states", tensor("hidden", ov::element::f32));
    predictor.set_tensor("gen_audio.code0", tensor("code0", ov::element::i32));
    for (size_t group = 0; group < 15; ++group) {
        ov::Tensor random(ov::element::f32, {1, 1, 1, 1});
        *random.data<float>() = array("random").data<float>()[group];
        predictor.set_tensor("gen_audio.random." + std::to_string(group), random);
    }
    for (int repeat = 0; repeat < 2; ++repeat) {
        predictor.infer();
        const auto codes = predictor.get_tensor("gen_audio.codes");
        ASSERT_EQ(codes.get_size(), array("codes").num_vals);
        for (size_t i = 0; i < codes.get_size(); ++i)
            EXPECT_EQ(codes.data<const int32_t>()[i], array("codes").data<int32_t>()[i]);
        compare(predictor.get_tensor("gen_audio.embeddings"), "feedback");
        for (int group = 1; group < 15; ++group)
            compare(predictor.get_tensor("gen_audio.logits." + std::to_string(group)),
                    "logits" + std::to_string(group));
    }
    auto wave = component(true);
    wave.set_tensor("gen_audio.audio_codes", tensor("wave_codes", ov::element::i32));
    for (int repeat = 0; repeat < 2; ++repeat) {
        size_t states = 0;
        for (const auto& input : wave.get_compiled_model().inputs()) {
            if (input.get_any_name().find("gen_audio.state_in.") != 0)
                continue;
            ov::Tensor state(input.get_element_type(), input.get_shape());
            std::memset(state.data(), 0, state.get_byte_size());
            wave.set_tensor(input.get_any_name(), state);
            ++states;
        }
        EXPECT_EQ(states, 38u);
        for (int step = 0; step < 2; ++step) {
            wave.infer();
            compare(wave.get_tensor("gen_audio.waveform"), "waveform" + std::to_string(step));
            for (const auto& output : wave.get_compiled_model().outputs()) {
                const auto name = output.get_any_name();
                if (name.find("gen_audio.state_out.") != 0)
                    continue;
                const auto value = wave.get_tensor(name);
                ov::Tensor copied(value.get_element_type(), value.get_shape());
                value.copy_to(copied);
                wave.set_tensor("gen_audio.state_in." + name.substr(std::string("gen_audio.state_out.").size()),
                                copied);
            }
        }
    }
}

TEST_F(GGUFMMProj, Qwen3TTSSamplingUpperTailStaysInRetainedCandidates) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/mmproj_accuracy/qwen3tts_gen.npz");
    const ov_gguf_test::TemporaryGguf file(ov_gguf_test::npz_array(arrays, "model"));
    for (const auto top_p : {1.f, .22f}) {
        SCOPED_TRACE(top_p);
        auto loaded = get_gguf_data(file.path);
        auto& metadata = std::get<0>(loaded);
        metadata["general.sampling.top_k"] = 50;
        metadata["general.sampling.top_p"] = top_p;
        auto& head = std::get<1>(loaded).at("a.gen.code.head.weight");
        auto head_shape = head.shape;
        head_shape[1] = 50;
        ov::Tensor uniform_head(head.data.get_element_type(), head_shape);
        std::memset(uniform_head.data(), 0, uniform_head.get_byte_size());
        head = GgufWeight(uniform_head);
        head.source_name = "a.gen.code.head.weight";
        const detail::MetadataStore meta_store{metadata};
        detail::WeightStore store{std::get<1>(loaded)};
        auto builder = make_mmproj_builder(BuildContext{GgufMetadata(meta_store), "clip", &store});
        std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(builder->build());
        FrontEnd frontend;
        auto full = frontend.convert(frontend.load(decoder));
        ov::OutputVector outputs{full->output("gen_audio.codes")};
        if (top_p < 1.f) {
            for (const auto& node : full->get_ordered_ops())
                if (const auto topk = ov::as_type_ptr<ov::op::v11::TopK>(node))
                    outputs.push_back(topk->output(1));
            ASSERT_EQ(outputs.size(), 16u);
        }
        auto codes = std::make_shared<ov::Model>(outputs, full->get_parameters())->clone();
        const auto parameters = codes->get_parameters();
        for (const auto& parameter : parameters)
            if (parameter->output(0).get_target_inputs().empty())
                codes->remove_parameter(parameter);
        auto request = ov::Core{}
                           .compile_model(codes,
                                          "CPU",
                                          ov::hint::inference_precision(ov::element::f32),
                                          ov::hint::dynamic_quantization_group_size(0),
                                          ov::inference_num_threads(2))
                           .create_infer_request();
        for (const auto& input : codes->inputs()) {
            const auto name = input.get_any_name();
            ov::Tensor values(input.get_element_type(), input.get_shape());
            if (name.find("gen_audio.random.") == 0)
                *values.data<float>() = std::nextafter(1.f, 0.f);
            else
                std::memset(values.data(), 0, values.get_byte_size());
            request.set_tensor(name, values);
        }
        request.infer();
        const auto output = request.get_output_tensor(0);
        ASSERT_EQ(output.get_size(), 16u);
        EXPECT_EQ(output.data<const int32_t>()[0], 0);
        for (size_t group = 1; group < output.get_size(); ++group) {
            if (top_p == 1.f) {
                EXPECT_EQ(output.data<const int32_t>()[group], 49);
            } else {
                const auto candidates = request.get_output_tensor(group);
                ASSERT_EQ(candidates.get_size(), 50u);
                EXPECT_EQ(output.data<const int32_t>()[group], candidates.data<const int32_t>()[11]);
            }
        }
    }
}

TEST_P(GGUFMMProjAccuracy, EmbeddingsMatchLlamaCPU) {
    if (std::string(GetParam()).find("resampler") == 0) {
        const std::string name = GetParam();
        EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.query_count"}),
                  name == "resampler_v2"   ? "96"
                  : name == "resampler_v4" ? "64"
                                           : "3");
        EXPECT_EQ(model->get_rt_info<std::string>({"gguf_mmproj", "vision.minicpmv_version"}),
                  name == "resampler_v2"   ? "2"
                  : name == "resampler_v4" ? "4"
                                           : "3");
    }
    auto request = compile(model);
    const auto& inputs = array("inputs");
    auto data = tensor("inputs", ov::element::f32);
    const bool audio = model->has_rt_info({"gguf_mmproj", "audio.projector"});
    request.set_tensor(audio ? "audio.features" : "vision.pixel_values", data);
    if (audio) {
        const auto frames = inputs.shape.back() / 2;
        ov::Tensor ids(ov::element::i32, {1, 1, 1, frames});
        for (size_t i = 0; i < frames; ++i)
            ids.data<int32_t>()[i] = int32_t(i);
        request.set_tensor("audio.position_ids", ids);
    }
    for (const auto& input : model->inputs()) {
        const auto name = input.get_any_name();
        if (name.rfind("vision.", 0) == 0 && name != "vision.pixel_values") {
            request.set_tensor(name, tensor(name.substr(7), input.get_element_type()));
        }
    }
    request.infer();
    const auto actual = request.get_output_tensor();
    const auto& expected = array("embeddings");
    ASSERT_EQ(actual.get_shape(), expected.shape);
    ov_gguf_test::expect_nmse_below(
        ov_gguf_test::nmse(actual.data<const float>(), expected.data<float>(), actual.get_size()),
        1e-5);

    // Adaptation must preserve every feature, including the channel-packed
    // DeepStack branches, while exposing independently executable modalities.
    auto adapted = model->clone();
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter(audio ? Adapter::Modality::AUDIO : Adapter::Modality::VISION).run_on_model(adapted);
    auto adapted_request = compile(adapted);
    for (const auto& input : adapted->inputs())
        adapted_request.set_tensor(
            input.get_any_name(),
            request.get_tensor(std::string(audio ? "audio." : "vision.") + input.get_any_name()));
    adapted_request.infer();
    const size_t branches = adapted->outputs().size();
    const size_t width = expected.shape.back() / branches;
    for (size_t branch = 0; branch < branches; ++branch) {
        const auto output = adapted_request.get_output_tensor(branch);
        EXPECT_EQ(output.get_shape(), (ov::Shape{expected.shape[1], expected.shape[2], width}));
        ov_gguf_test::Nmse adapted_metric;
        for (size_t i = 0; i < output.get_size(); ++i)
            adapted_metric.add(output.data<const float>()[i],
                               expected.data<float>()[(i / width) * width * branches + branch * width + i % width]);
        ov_gguf_test::expect_nmse_below(adapted_metric, 1e-5);
    }
}

class GGUFMMProjDynamicAccuracy : public GGUFMMProjAccuracy {};
class GGUFMMProjMiniCpmPackedAccuracy : public GGUFMMProjAccuracy {};

TEST_P(GGUFMMProjMiniCpmPackedAccuracy, PackedGridsMatchLlamaCPU) {
    const std::string family = GetParam();
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    auto adapted = model->clone();
    Adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS).run_on_model(adapted);
    auto request = compile(adapted);
    const size_t patch = 2;
    for (const auto step : {0, 1, 0}) {
        const auto prefix = std::to_string(step) + ".";
        const auto& source = array(prefix + "pixel_values");
        const auto rows = source.shape[2] / patch;
        const auto cols = source.shape[3] / patch;
        ov::Tensor packed(ov::element::f32, {1, 3, patch, rows * cols * patch});
        for (size_t channel = 0; channel < 3; ++channel)
            for (size_t y = 0; y < rows; ++y)
                for (size_t x = 0; x < cols; ++x)
                    for (size_t dy = 0; dy < patch; ++dy)
                        for (size_t dx = 0; dx < patch; ++dx)
                            packed.data<float>()[(channel * patch + dy) * rows * cols * patch + (y * cols + x) * patch +
                                                 dx] =
                                source.data<float>()[(channel * rows * patch + y * patch + dy) * cols * patch +
                                                     x * patch + dx];
        request.set_tensor("pixel_values", packed);
        ov::Tensor positions(ov::element::i64, {rows * cols});
        const auto& position_values = array(prefix + "position_ids");
        std::copy_n(position_values.data<int32_t>(), rows * cols, positions.data<int64_t>());
        request.set_tensor("position_ids", positions);
        ov::Tensor grid(ov::element::i64, {2});
        grid.data<int64_t>()[0] = rows;
        grid.data<int64_t>()[1] = cols;
        request.set_tensor("patch_grid", grid);
        const auto interleave = [&](const std::string& name) {
            const auto count = array(prefix + name + ".indices.0").num_vals;
            ov::Tensor indices(ov::element::i64, {count * 4});
            for (size_t part = 0; part < 4; ++part) {
                const auto& values = array(prefix + name + ".indices." + std::to_string(part));
                for (size_t i = 0; i < count; ++i)
                    indices.data<int64_t>()[i * 4 + part] = values.data<int32_t>()[i];
            }
            return indices;
        };
        request.set_tensor("merge_index", interleave("merger"));
        const bool windowed = family == "minicpmv4_7";
        request.set_tensor("window_index", interleave(windowed ? "vit_merger" : "merger"));
        request.infer();
        const auto output = request.get_output_tensor();
        const auto& expected = array(prefix + "embeddings");
        ASSERT_EQ(output.get_shape(), (ov::Shape{expected.shape[2], expected.shape[3]}));
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(output.data<const float>(), expected.data<float>(), output.get_size()),
            1e-5);
    }
}

INSTANTIATE_TEST_SUITE_P(Reference,
                         GGUFMMProjMiniCpmPackedAccuracy,
                         ::testing::Values("minicpmv4_7", "minicpmv4_7_4x"));

// The low-contrast fixture's patch projection cancels to rounding noise, which differs with the
// platform's summation order (3e-5 on ARM64). Dropping its recentering raises the error to 1e-3.
double dynamic_accuracy_limit(const std::string& family) {
    return family == "gemma4uv_low_contrast" ? 1e-4 : 1e-5;
}

TEST_P(GGUFMMProjDynamicAccuracy, ReusesCompiledModelAcrossGrids) {
    const std::string family = GetParam();
    if (family == "gemma3nv" || family == "gemma3nv_uir" || family == "gemma3nv_attention") {
        const auto& first = array("0.pixel_values");
        const auto& second = array("1.pixel_values");
        ASSERT_EQ(first.shape, second.shape);
        EXPECT_FALSE(std::equal(first.data<float>(), first.data<float>() + first.num_vals, second.data<float>()));
    }
    for (bool adapt : {false, true}) {
        auto current = model->clone();
        const bool audio = model->has_rt_info({"gguf_mmproj", "audio.projector"});
        using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
        if (adapt)
            Adapter(audio ? Adapter::Modality::AUDIO : Adapter::Modality::VISION).run_on_model(current);
        auto request = compile(current);
        for (int step : {0, 1, 0}) {
            for (const auto& input : current->inputs()) {
                const auto name = input.get_any_name();
                const auto key = std::to_string(step) + "." + (adapt ? name : name.substr(audio ? 6 : 7));
                request.set_tensor(name, tensor(key, input.get_element_type()));
            }
            request.infer();
            const auto output = request.get_output_tensor();
            const auto& expected = array(std::to_string(step) + ".embeddings");
            auto shape = expected.shape;
            if (adapt)
                shape.erase(shape.begin());
            ASSERT_EQ(output.get_shape(), shape);
            ov_gguf_test::expect_nmse_below(
                ov_gguf_test::nmse(output.data<const float>(), expected.data<float>(), output.get_size()),
                dynamic_accuracy_limit(GetParam()),
                std::string(GetParam()) + " step=" + std::to_string(step) + " adapted=" + std::to_string(adapt));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Reference,
                         GGUFMMProjDynamicAccuracy,
                         ::testing::Values("muse-glimmer",
                                           "muse-glimmer_pair",
                                           "muse-glimmer-1.5",
                                           "muse-glimmer-1.5_video",
                                           "inkling2v",
                                           "qwen2.5vl_merger_grids",
                                           "resampler_grids",
                                           "pixtral",
                                           "pixtral_merge",
                                           "phi4",
                                           "lfm2",
                                           "lfm2_no_norm",
                                           "lfm2a",
                                           "gemma4v",
                                           "gemma4v_one_sided",
                                           "gemma4uv",
                                           "gemma4uv_low_contrast",
                                           "gemma4ua",
                                           "minicpmv4_6",
                                           "minicpmv4_7",
                                           "minicpmv4_7_4x",
                                           "minicpm_ocr_1_0_4x",
                                           "qwen3a",
                                           "qwen3tts_spkenc",
                                           "gemma3nv",
                                           "gemma3nv_uir",
                                           "gemma3nv_attention",
                                           "gemma4a",
                                           "deepseekocr",
                                           "deepseekocr2",
                                           "deepseekocr_resize",
                                           "deepseekocr_overview",
                                           "deepseekocr2_overview"));

class GGUFMMProjAddedGenAIContracts : public GGUFMMProjAccuracy {};

TEST_P(GGUFMMProjAddedGenAIContracts, PublicAdaptationMatchesReferenceAfterIRReload) {
    const bool vision = std::string(GetParam()).find("gemma3nv") == 0;
    for (const auto& source : {model, ov_gguf_test::reload_ir_model(model)}) {
        const auto models = ov::frontend::gguf::adapt_to_genai(source->clone());
        ASSERT_EQ(models.size(), 1u);
        const auto& adapted = models.at(vision ? "vision_embeddings" : "audio_embeddings");
        ASSERT_EQ(adapted->inputs().size(), 1u);
        ASSERT_EQ(adapted->outputs().size(), 1u);
        EXPECT_NO_THROW(adapted->input(vision ? "pixel_values" : "features"));
        EXPECT_NO_THROW(adapted->output(vision ? "image_features" : "audio_features"));
        auto request = compile(adapted);
        for (const auto step : {0, 1, 0}) {
            const auto prefix = std::to_string(step) + ".";
            request.set_tensor(vision ? "pixel_values" : "features",
                               tensor(prefix + (vision ? "pixel_values" : "features"), ov::element::f32));
            request.infer();
            const auto output = request.get_output_tensor();
            const auto& expected = array(prefix + "embeddings");
            auto shape = expected.shape;
            shape.erase(shape.begin());
            ASSERT_EQ(output.get_shape(), shape);
            ov_gguf_test::expect_nmse_below(
                ov_gguf_test::nmse(output.data<const float>(), expected.data<float>(), output.get_size()),
                1e-5);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    Reference,
    GGUFMMProjAddedGenAIContracts,
    ::testing::Values("gemma3nv", "gemma3nv_uir", "gemma3nv_attention", "qwen3a", "qwen3tts_spkenc"));

INSTANTIATE_TEST_SUITE_P(Reference,
                         GGUFMMProjAccuracy,
                         ::testing::Values("gemma3",
                                           "gemma3_fused",
                                           "gemma3_legacy",
                                           "idefics3",
                                           "janus_pro",
                                           "qwen2a",
                                           "ultravox",
                                           "voxtral",
                                           "musicflamingo",
                                           "mlp",
                                           "mlp_norm",
                                           "mlp_feature",
                                           "meralion",
                                           "glma",
                                           "qwen2vl_merger",
                                           "qwen2.5vl_merger",
                                           "qwen3vl_merger",
                                           "internvl",
                                           "internvl_qknorm",
                                           "qwen2.5vl_merger_window_video",
                                           "voxtral_odd",
                                           "resampler",
                                           "resampler_v2",
                                           "resampler_v4",
                                           "resampler_legacy",
                                           "meralion_frame_norm"));
class GGUFMMProjGenAIVisionLayout : public GGUFMMProjAccuracy {
protected:
    ov::Tensor reference(const std::string& step) {
        auto source = model->clone();
        std::map<std::string, ov::Tensor> inputs;
        for (const auto& input : source->inputs()) {
            const auto name = input.get_any_name().substr(std::string("vision.").size());
            const auto key = step.empty() && name == "pixel_values" ? "inputs" : step + name;
            inputs[input.get_any_name()] = tensor(key, input.get_element_type());
        }
        return infer(source, inputs).front();
    }
    int64_t metadata(const std::string& key) const {
        return std::stoll(model->get_rt_info<std::string>({"gguf_mmproj", key}));
    }
    std::vector<ov::Tensor> infer(const std::shared_ptr<ov::Model>& current,
                                  const std::map<std::string, ov::Tensor>& inputs) {
        auto request = compile(current);
        for (const auto& [name, value] : inputs)
            request.set_tensor(name, value);
        request.infer();
        std::vector<ov::Tensor> outputs;
        for (size_t i = 0; i < current->outputs().size(); ++i) {
            const auto output = request.get_output_tensor(i);
            outputs.emplace_back(output.get_element_type(), output.get_shape());
            output.copy_to(outputs.back());
        }
        return outputs;
    }
};

TEST_P(GGUFMMProjGenAIVisionLayout, MatchesSourceGraph) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    Adapter adapter(Adapter::Modality::VISION, Adapter::Layout::VISION_ENCODERS);
    auto adapted = model->clone();
    ASSERT_TRUE(adapter.run_on_model(adapted));
    const auto& models = adapter.get_vision_models();
    const auto projector = model->get_rt_info<std::string>({"gguf_mmproj", "vision.projector"});
    ASSERT_EQ(models.size(), projector == "qwen3vl_merger" ? 3u : 1u);
    EXPECT_EQ(models.at(projector == "qwen3vl_merger" ? "vision_embeddings_merger" : "vision_embeddings"), adapted);
    const auto patch = size_t(metadata("vision.patch_size"));
    const bool steps = std::any_of(arrays.begin(), arrays.end(), [](const auto& entry) {
        return entry.first == "0.embeddings";
    });
    for (const std::string& step : steps ? std::vector<std::string>{"0.", "1."} : std::vector<std::string>{""}) {
        SCOPED_TRACE(projector + " " + step);
        const auto image = tensor(steps ? step + "pixel_values" : "inputs", ov::element::f32);
        const auto& shape = image.get_shape();
        const size_t height = shape[2], width = shape[3], rows = height / patch, cols = width / patch;
        const size_t count = rows * cols;
        const auto pixel = [&](size_t frame, size_t channel, size_t patch_index, size_t y, size_t x) {
            const size_t row = patch_index / cols * patch + y, col = patch_index % cols * patch + x;
            return image.data<const float>()[((frame * 3 + channel) * height + row) * width + col];
        };
        std::vector<ov::Tensor> actual;
        if (projector == "lfm2") {
            actual =
                infer(models.at("vision_embeddings"),
                      {{"pixel_values", image}, {"merge_indices", tensor(step + "merge_indices", ov::element::i32)}});
        } else if (projector == "gemma3") {
            actual = infer(models.at("vision_embeddings"), {{"pixel_values", image}});
        } else if (projector == "gemma4v" || projector == "gemma4uv") {
            const size_t padded = count + 3, dim = patch * patch * 3;
            ov::Tensor values(ov::element::f32, {1, padded, dim});
            ov::Tensor positions(ov::element::i64, {1, padded, 2});
            std::fill_n(values.data<float>(), values.get_size(), 0.f);
            std::fill_n(positions.data<int64_t>(), positions.get_size(), int64_t{-1});
            const auto x = tensor(step + "position_x", ov::element::i32);
            const auto y = tensor(step + "position_y", ov::element::i32);
            for (size_t i = 0; i < count; ++i) {
                positions.data<int64_t>()[2 * i] = x.data<const int32_t>()[i];
                positions.data<int64_t>()[2 * i + 1] = y.data<const int32_t>()[i];
                for (size_t py = 0; py < patch; ++py)
                    for (size_t px = 0; px < patch; ++px)
                        for (size_t c = 0; c < 3; ++c)
                            values.data<float>()[i * dim + (py * patch + px) * 3 + c] = pixel(0, c, i, py, px);
            }
            actual =
                infer(models.at("vision_embeddings"), {{"pixel_values", values}, {"image_position_ids", positions}});
        } else if (projector == "muse-glimmer" || projector == "muse-glimmer-1.5") {
            const size_t dim = 3 * patch * patch;
            ov::Tensor values(ov::element::f32, {count, dim});
            for (size_t i = 0; i < count; ++i)
                for (size_t c = 0; c < 3; ++c)
                    for (size_t py = 0; py < patch; ++py)
                        for (size_t px = 0; px < patch; ++px)
                            values.data<float>()[i * dim + (c * patch + py) * patch + px] = pixel(0, c, i, py, px);
            ov::Tensor grid(ov::element::i64, {1, 3});
            grid.data<int64_t>()[0] = 1;
            grid.data<int64_t>()[1] = int64_t(rows);
            grid.data<int64_t>()[2] = int64_t(cols);
            actual = infer(models.at("vision_embeddings"), {{"pixel_values", values}, {"image_grid_thw", grid}});
        } else {
            ASSERT_EQ(projector, "qwen3vl_merger");
            const auto order = tensor("patch_indices", ov::element::i32);
            const size_t dim = 6 * patch * patch;
            ov::Tensor hidden(ov::element::f32, {count, dim});
            for (size_t j = 0; j < count; ++j)
                for (size_t c = 0; c < 3; ++c)
                    for (size_t t = 0; t < 2; ++t)
                        for (size_t py = 0; py < patch; ++py)
                            for (size_t px = 0; px < patch; ++px)
                                hidden.data<float>()[j * dim + ((c * 2 + t) * patch + py) * patch + px] =
                                    pixel(t, c, size_t(order.data<const int32_t>()[j]), py, px);
            auto embeddings = infer(models.at("vision_embeddings"), {{"hidden_states", hidden}}).front();
            const size_t embedding_width = embeddings.get_shape()[1];

            const auto& pos_model = models.at("vision_embeddings_pos");
            size_t side = 0;
            for (const auto& node : pos_model->get_ordered_ops()) {
                if (ov::is_type<ov::op::v8::Gather>(node))
                    side = size_t(std::lround(std::sqrt(double(node->get_input_shape(0)[0]))));
            }
            ASSERT_GT(side, 1u);
            ov::Tensor indices(ov::element::i64, {4, count});
            std::vector<float> weights(4 * count);
            for (size_t i = 0; i < count; ++i) {
                const float h = rows > 1 ? float(i / cols) * float(side - 1) / float(rows - 1) : 0.f;
                const float w = cols > 1 ? float(i % cols) * float(side - 1) / float(cols - 1) : 0.f;
                const size_t h0 = size_t(h), w0 = size_t(w);
                const size_t h1 = std::min(h0 + 1, side - 1), w1 = std::min(w0 + 1, side - 1);
                const float dh = h - float(h0), dw = w - float(w0);
                const size_t corners[] = {h0 * side + w0, h0 * side + w1, h1 * side + w0, h1 * side + w1};
                const float corner_weights[] = {(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw};
                for (size_t k = 0; k < 4; ++k) {
                    indices.data<int64_t>()[k * count + i] = int64_t(corners[k]);
                    weights[k * count + i] = corner_weights[k];
                }
            }
            const auto table = infer(pos_model, {{"input", indices}}).front();
            for (size_t j = 0; j < count; ++j) {
                const size_t i = size_t(order.data<const int32_t>()[j]);
                for (size_t k = 0; k < 4; ++k)
                    for (size_t d = 0; d < embedding_width; ++d)
                        embeddings.data<float>()[j * embedding_width + d] +=
                            weights[k * count + i] * table.data<const float>()[(k * count + i) * embedding_width + d];
            }

            const auto head = metadata("clip.vision.embedding_length") / metadata("clip.vision.attention.head_count");
            const size_t half = size_t(head / 4);
            const auto ids = tensor("position_ids", ov::element::i32);
            ov::Tensor rotary(ov::element::f32, {count, 2 * half});
            for (size_t j = 0; j < count; ++j)
                for (size_t q = 0; q < half; ++q) {
                    const float frequency = std::pow(10000.f, -float(q) / float(half));
                    rotary.data<float>()[j * 2 * half + q] = float(ids.data<const int32_t>()[j]) * frequency;
                    rotary.data<float>()[j * 2 * half + half + q] =
                        float(ids.data<const int32_t>()[count + j]) * frequency;
                }
            ov::Tensor mask(ov::element::f32, {1, count, count});
            std::fill_n(mask.data<float>(), mask.get_size(), 0.f);
            actual = infer(models.at("vision_embeddings_merger"),
                           {{"hidden_states", embeddings}, {"attention_mask", mask}, {"rotary_pos_emb", rotary}});
        }
        const auto expected = reference(step);
        const auto oracle = tensor(step + "embeddings", ov::element::f32);
        ASSERT_EQ(oracle.get_size(), expected.get_size());
        const size_t tokens = expected.get_shape()[2], packed = expected.get_shape()[3];
        size_t offset = 0;
        for (const auto& output : actual) {
            const size_t levels =
                output.get_shape().size() == 3 && output.get_shape()[0] != 1 ? output.get_shape()[0] : 1;
            const size_t level_width = output.get_shape().back();
            ASSERT_EQ(output.get_size(), levels * tokens * level_width);
            ov_gguf_test::Nmse metric, oracle_metric;
            for (size_t level = 0; level < levels; ++level)
                for (size_t t = 0; t < tokens; ++t)
                    for (size_t d = 0; d < level_width; ++d) {
                        const auto value = output.data<const float>()[(level * tokens + t) * level_width + d];
                        const auto index = t * packed + offset + level * level_width + d;
                        metric.add(value, expected.data<const float>()[index]);
                        oracle_metric.add(value, oracle.data<const float>()[index]);
                    }
            ov_gguf_test::expect_nmse_below(metric, 1e-10);
            ov_gguf_test::expect_nmse_below(oracle_metric, 1e-5);
            offset += levels * level_width;
        }
        EXPECT_EQ(offset, packed);
    }
}

INSTANTIATE_TEST_SUITE_P(Reference,
                         GGUFMMProjGenAIVisionLayout,
                         ::testing::Values("gemma3",
                                           "gemma4v",
                                           "gemma4v_one_sided",
                                           "gemma4uv",
                                           "muse-glimmer",
                                           "muse-glimmer-1.5",
                                           "qwen3vl_merger",
                                           "lfm2",
                                           "lfm2_no_norm"));

// adapt_to_genai owns the GenAI input layouts: CLIP-style encoders accept an image batch and Gemma4
// audio accepts [1, frames, width] features with a prefix mask.
class GGUFMMProjGenAIModels : public GGUFMMProjGenAIVisionLayout {};

TEST_P(GGUFMMProjGenAIModels, MatchReference) {
    const std::string family = GetParam();
    const bool audio = family.find("gemma4") == 0;
    const auto models = ov::frontend::gguf::adapt_to_genai(model);
    ASSERT_EQ(models.size(), 1u);
    const auto& adapted = models.at(audio ? "audio_embeddings" : "vision_embeddings");
    const auto check = [&](const ov::Tensor& actual, const std::string& key, size_t batch) {
        const auto& expected = array(key);
        ASSERT_EQ(actual.get_shape(), (ov::Shape{batch, expected.shape[2], expected.shape[3]}));
        const size_t size = expected.num_vals;
        for (size_t b = 0; b < batch; ++b)
            ov_gguf_test::expect_nmse_below(
                ov_gguf_test::nmse(actual.data<const float>() + b * size, expected.data<float>(), size),
                dynamic_accuracy_limit(GetParam()));
    };
    if (!audio) {
        const auto image = tensor("inputs", ov::element::f32);
        auto shape = image.get_shape();
        shape[0] = 2;
        ov::Tensor batch(ov::element::f32, shape);
        for (size_t b = 0; b < 2; ++b)
            std::memcpy(batch.data<float>() + b * image.get_size(), image.data<const float>(), image.get_byte_size());
        check(infer(adapted, {{"pixel_values", batch}}).front(), "embeddings", 2);
        return;
    }
    const bool unified = family == "gemma4ua";
    for (const std::string step : {"0.", "1."}) {
        SCOPED_TRACE(step);
        const auto source = tensor(step + (unified ? "waveform_frames" : "features"), ov::element::f32);
        const size_t rows = source.get_shape()[2], columns = source.get_shape()[3];
        std::map<std::string, ov::Tensor> inputs;
        if (unified) {
            inputs["input_features"] = ov::Tensor(ov::element::f32, {1, rows, columns}, source.data());
        } else {
            // Two padded frames past the mask must not reach the encoder.
            const size_t frames = columns + 2;
            ov::Tensor features(ov::element::f32, {1, frames, rows});
            ov::Tensor mask(ov::element::boolean, {1, frames});
            std::fill_n(features.data<float>(), features.get_size(), 1e3f);
            for (size_t t = 0; t < frames; ++t) {
                mask.data<bool>()[t] = t < columns;
                for (size_t m = 0; t < columns && m < rows; ++m)
                    features.data<float>()[t * rows + m] = source.data<const float>()[m * columns + t];
            }
            inputs = {{"input_features", features}, {"input_features_mask", mask}};
        }
        const auto outputs = infer(adapted, inputs);
        ASSERT_EQ(outputs.size(), unified ? 1u : 2u);
        check(outputs.front(), step + "embeddings", 1);
        if (!unified) {
            EXPECT_EQ(outputs[1].get_shape(), (ov::Shape{1, array(step + "embeddings").shape[2]}));
            const auto* valid = outputs[1].data<const bool>();
            EXPECT_TRUE(std::all_of(valid, valid + outputs[1].get_size(), [](bool value) {
                return value;
            }));
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Reference, GGUFMMProjGenAIModels, ::testing::Values("mlp", "internvl", "gemma4a", "gemma4ua"));

std::pair<std::shared_ptr<ov::Model>, ov::frontend::gguf::ModelContract> component_contract_model() {
    const auto parameter = [](const std::string& name, const ov::Shape& shape) {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        input->set_friendly_name(name);
        input->output(0).set_names({name});
        return input;
    };
    auto samples = parameter("audio.samples", {1, 1, 2, 2});
    auto score = parameter("score_input", {1, 1, 2, 2});
    auto lookup = parameter("lookup_input", {1, 1, 2, 2});
    auto render = parameter("render_input", {1, 1, 2, 2});
    auto encoder_state = parameter("audio.cache.counter", {1, 1, 1, 1});
    auto speech_state = parameter("speech.cache.counter", {1, 1, 1, 1});
    auto one = ov::op::v0::Constant::create(ov::element::f32, {}, {1.f});
    auto audio = std::make_shared<ov::op::v1::Add>(samples, encoder_state);
    auto rendered = std::make_shared<ov::op::v1::Add>(render, speech_state);
    auto encoder_update = std::make_shared<ov::op::v1::Add>(encoder_state, one);
    auto speech_update = std::make_shared<ov::op::v1::Add>(speech_state, one);
    auto window = ov::op::v0::Constant::create(ov::element::f32, {1}, {2.f});
    audio->output(0).set_names({"audio.embeddings"});
    score->output(0).set_names({"scores"});
    lookup->output(0).set_names({"lookup"});
    rendered->output(0).set_names({"rendered"});
    window->output(0).set_names({"window"});
    encoder_update->output(0).set_names({"encoder_update"});
    speech_update->output(0).set_names({"speech_update"});
    auto model = std::make_shared<ov::Model>(
        ov::OutputVector{audio, score, lookup, rendered, window, encoder_update, speech_update},
        ov::ParameterVector{samples, score, lookup, render, encoder_state, speech_state});
    model->get_results()[5]->set_friendly_name("encoder_update");
    model->get_results()[6]->set_friendly_name("speech_update");
    model->get_rt_info()["gguf_architecture"] = std::string("custom-mmproj");
    model->get_rt_info()["gguf_mmproj"] = ov::AnyMap{{"audio.projector", std::string("custom-audio")}};
    model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()] =
        std::vector<std::string>{"audio.cache.counter", "encoder_update", "speech.cache.counter", "speech_update"};
    ov::frontend::gguf::ModelContract contract;
    contract.component_groups = {{"audio", {"encoder", {{"encoder", {{"audio.embeddings"}, "audio.cache."}}}}},
                                 {"audio_generation",
                                  {"lookup",
                                   {{"score", {{"scores"}, ""}},
                                    {"lookup", {{"lookup"}, ""}},
                                    {"renderer", {{"rendered", "window"}, "speech.cache."}}}}}};
    ov::frontend::gguf::write_model_contract(model, contract);
    return {model, contract};
}

TEST(GGUFMMProjContract, DeclaredComponentsPreservePrimaryNamesStateAndIR) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    using ov::frontend::gguf::pass::GGUFMakeStateful;
    const auto native = component_contract_model().first;
    ov::Core core;
    for (const bool stateful : {false, true}) {
        for (const bool reload : {false, true}) {
            auto source = native->clone();
            if (stateful) {
                ASSERT_TRUE(GGUFMakeStateful().run_on_model(source));
            }
            if (reload)
                source = ov_gguf_test::reload_ir_model(source);
            const auto run_stream = [&](const std::shared_ptr<ov::Model>& model,
                                        const std::string& input,
                                        const std::string& output,
                                        const std::string& state_name,
                                        const ov::Shape& expected_shape) {
                GGUFMakeStateful().run_on_model(model);
                ASSERT_EQ(model->get_variables().size(), 1);
                auto request = core.compile_model(model, "CPU").create_infer_request();
                const auto states = request.query_state();
                ASSERT_EQ(states.size(), 1);
                EXPECT_EQ(states[0].get_name(), state_name);
                ov::Tensor data(ov::element::f32, {1, 1, 2, 2});
                std::fill_n(data.data<float>(), 4, 4.f);
                request.set_tensor(input, data);
                for (const float expected : {4.f, 5.f}) {
                    request.infer();
                    auto actual = request.get_tensor(output);
                    ASSERT_EQ(actual.get_shape(), expected_shape);
                    for (size_t i = 0; i < actual.get_size(); ++i)
                        EXPECT_EQ(actual.data<float>()[i], expected);
                }
                request.reset_state();
                request.infer();
                EXPECT_EQ(request.get_tensor(output).data<float>()[0], 4.f);
            };
            auto audio = source->clone();
            ASSERT_TRUE(Adapter(Adapter::Modality::AUDIO).run_on_model(audio));
            if (!stateful) {
                EXPECT_EQ(audio->input("audio.cache.counter").get_any_name(), "audio.cache.counter");
            }
            run_stream(audio, "samples", "audio_features", "audio.cache.counter", {1, 2, 2});
            const auto public_models = ov::frontend::gguf::adapt_to_genai(source->clone());
            ASSERT_EQ(public_models.size(), 4);
            EXPECT_EQ(public_models.at("audio_generation_score")->get_parameters().size(), 1);
            EXPECT_EQ(public_models.at("audio_generation_lookup")->get_parameters().size(), 1);
            run_stream(public_models.at("audio_embeddings"),
                       "samples",
                       "audio_features",
                       "audio.cache.counter",
                       {1, 2, 2});
            run_stream(public_models.at("audio_generation_renderer"),
                       "render_input",
                       "rendered",
                       "speech.cache.counter",
                       {1, 1, 2, 2});
            Adapter adapter(Adapter::Modality::AUDIO_GENERATION);
            ASSERT_TRUE(adapter.run_on_model(source));
            const auto& models = adapter.get_audio_generation_models();
            ASSERT_EQ(models.size(), 3);
            EXPECT_EQ(models.at("lookup"), source);
            EXPECT_EQ(models.at("score")->get_parameters().size(), 1);
            EXPECT_EQ(models.at("lookup")->get_parameters().size(), 1);
            EXPECT_TRUE(models.at("score")->get_sinks().empty());
            EXPECT_TRUE(models.at("lookup")->get_sinks().empty());
            auto renderer = ov_gguf_test::reload_ir_model(models.at("renderer"));
            EXPECT_EQ(renderer->output("window").get_shape(), (ov::Shape{1}));
            run_stream(renderer, "render_input", "rendered", "speech.cache.counter", {1, 1, 2, 2});
        }
    }
}

TEST(GGUFMMProjContract, StatefulPrimaryDoesNotDuplicateVariableRegistration) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    auto [model, contract] = component_contract_model();
    contract.component_groups.at("audio_generation").primary = "renderer";
    ov::frontend::gguf::write_model_contract(model, contract);
    ASSERT_TRUE(ov::frontend::gguf::pass::GGUFMakeStateful().run_on_model(model));
    ASSERT_EQ(model->get_variables().size(), 2);
    Adapter adapter(Adapter::Modality::AUDIO_GENERATION);
    ASSERT_TRUE(adapter.run_on_model(model));
    EXPECT_EQ(adapter.get_audio_generation_models().at("renderer"), model);
    ASSERT_EQ(model->get_variables().size(), 1);
    EXPECT_EQ(model->get_variables().front()->get_info().variable_id, "speech.cache.counter");
    auto restored = ov_gguf_test::reload_ir_model(model);
    EXPECT_EQ(restored->get_variables().size(), 1);
}

TEST(GGUFMMProjContract, FriendlyNameOnlyComponentOutputIsExposedByTensorName) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2});
    input->output(0).set_names({"render_input"});
    auto output = std::make_shared<ov::op::v1::Add>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {1.f}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{input});
    model->get_results().front()->set_friendly_name("friendly_only");
    ASSERT_TRUE(model->get_results().front()->output(0).get_names().empty());
    model->get_rt_info()["gguf_architecture"] = std::string("custom-mmproj");
    ov::frontend::gguf::ModelContract contract;
    contract.component_groups["audio_generation"] = {"renderer", {{"renderer", {{"friendly_only"}, ""}}}};
    ov::frontend::gguf::write_model_contract(model, contract);
    for (const bool reload : {false, true}) {
        auto source = model->clone();
        if (reload)
            source = ov_gguf_test::reload_ir_model(source);
        Adapter adapter(Adapter::Modality::AUDIO_GENERATION);
        ASSERT_TRUE(adapter.run_on_model(source));
        auto component = adapter.get_audio_generation_models().at("renderer");
        EXPECT_NO_THROW(component->output("friendly_only"));
        auto restored = ov_gguf_test::reload_ir_model(component);
        EXPECT_NO_THROW(restored->output("friendly_only"));
        auto request = ov::Core{}.compile_model(restored, "CPU").create_infer_request();
        ov::Tensor data(ov::element::f32, {1, 2});
        std::fill_n(data.data<float>(), 2, 1.f);
        request.set_tensor("render_input", data);
        request.infer();
        EXPECT_EQ(request.get_tensor("friendly_only").data<float>()[0], 2.f);
    }
}

TEST(GGUFMMProjContract, DeclaredAuxiliaryOutputsSurviveExtractionCallbacksAndIR) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    using namespace ov::frontend::gguf;
    for (const std::string modality : {"vision", "audio"}) {
        for (const int mode : {0, 1, 2, 3, 4, 5}) {
            SCOPED_TRACE(modality + " mode=" + std::to_string(mode));
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 2, 2});
            input->set_friendly_name(modality + ".samples");
            input->output(0).set_names({modality + ".samples"});
            auto embeddings =
                std::make_shared<ov::op::v1::Add>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {1.f}));
            embeddings->output(0).set_names({modality + ".embeddings"});
            const bool passthrough = mode >= 3;
            auto length_input = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1});
            length_input->set_friendly_name(modality + ".lengths");
            std::shared_ptr<ov::Node> lengths = passthrough ? std::static_pointer_cast<ov::Node>(length_input)
                                                            : ov::op::v0::Constant::create(ov::element::i32, {1}, {2});
            lengths->output(0).set_names({modality + ".lengths"});
            auto discarded = ov::op::v0::Constant::create(ov::element::f32, {1}, {9.f});
            discarded->output(0).set_names({"discarded_output"});
            ov::ParameterVector inputs{input};
            if (passthrough)
                inputs.push_back(length_input);
            auto model = std::make_shared<ov::Model>(ov::OutputVector{embeddings, lengths, discarded}, inputs);
            ModelContract contract;
            contract.component_groups[modality] = {
                "encoder",
                {{"encoder", {{modality + ".embeddings", modality + ".lengths"}, ""}}}};
            write_model_contract(model, contract);
            bool called = false;
            const std::string features = modality == "vision" ? "image_features" : "audio_features";
            if (mode % 3 == 2) {
                auto adapter = std::make_shared<ModelAdapter>();
                adapter->transform = [&](const std::shared_ptr<ov::Model>& selected) {
                    called = true;
                    EXPECT_EQ(selected->get_results().size(), 2);
                    EXPECT_EQ(selected->output(0).get_any_name(), features);
                    EXPECT_NO_THROW(selected->output(modality + ".lengths"));
                    return ModelAdapterResult{selected, {}};
                };
                model->get_results().front()->get_rt_info()[ModelAdapterAttribute::get_type_info_static()] =
                    ModelAdapterAttribute(adapter);
            } else if (mode % 3 == 1) {
                model = ov_gguf_test::reload_ir_model(model);
            }
            ASSERT_TRUE(Adapter(modality == "vision" ? Adapter::Modality::VISION : Adapter::Modality::AUDIO)
                            .run_on_model(model));
            EXPECT_EQ(called, mode % 3 == 2);
            ASSERT_EQ(model->get_results().size(), 2);
            EXPECT_EQ(model->output(0).get_any_name(), features);
            if (passthrough) {
                ASSERT_NO_THROW(model->input("lengths"));
            }
            auto restored = ov_gguf_test::reload_ir_model(model);
            if (passthrough) {
                ASSERT_NO_THROW(restored->input("lengths"));
            }
            if (passthrough) {
                auto cloned = restored->clone();
                ASSERT_NO_THROW(cloned->input("lengths"));
            }
            auto compiled = ov::Core{}.compile_model(restored, "CPU");
            if (passthrough) {
                ASSERT_NO_THROW(compiled.input("lengths"));
            }
            auto request = compiled.create_infer_request();
            ov::Tensor data(ov::element::f32, {1, 1, 2, 2});
            std::fill_n(data.data<float>(), data.get_size(), 4.f);
            request.set_tensor("samples", data);
            if (passthrough) {
                ov::Tensor length(ov::element::i32, {1});
                length.data<int32_t>()[0] = 2;
                request.set_tensor("lengths", length);
            }
            request.infer();
            EXPECT_EQ(request.get_tensor(modality + ".lengths").data<int32_t>()[0], 2);
            auto actual = request.get_tensor(features);
            ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 2, 2}));
            for (size_t i = 0; i < actual.get_size(); ++i)
                EXPECT_EQ(actual.data<float>()[i], 5.f);
        }
    }
}

TEST(GGUFMMProjContract, InvalidComponentsLeaveSourceUnchanged) {
    using Adapter = ov::frontend::gguf::pass::AdaptMmprojToGenAI;
    auto [model, contract] = component_contract_model();
    contract.component_groups.at("audio_generation").models.at("renderer").outputs.push_back("missing_output");
    ov::frontend::gguf::write_model_contract(model, contract);
    const auto parameters = model->get_parameters();
    const auto results = model->get_results();
    const auto states = model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()];
    Adapter adapter(Adapter::Modality::AUDIO_GENERATION);
    EXPECT_THROW(adapter.run_on_model(model), ov::Exception);
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(model->get_results(), results);
    EXPECT_EQ(
        model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()].as<std::vector<std::string>>(),
        states.as<std::vector<std::string>>());
    EXPECT_TRUE(adapter.get_audio_generation_models().empty());
    contract.component_groups.at("audio_generation").primary = "missing_component";
    EXPECT_THROW(ov::frontend::gguf::write_model_contract(model, contract), ov::Exception);
    auto& groups = model->get_rt_info()["gguf_model_contract"].as<ov::AnyMap>().at("component_groups").as<ov::AnyMap>();
    groups.at("audio_generation").as<ov::AnyMap>().at("primary") = std::string("missing_component");
    EXPECT_THROW(adapter.run_on_model(model), ov::Exception);
    EXPECT_EQ(model->get_parameters(), parameters);
    EXPECT_EQ(model->get_results(), results);
}
}  // namespace
