// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "weight_streaming.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "intel_gpu/runtime/internal_properties.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/properties.hpp"
#include "test_utils.h"

#ifdef OV_GPU_WITH_OCL_RT

#    include "openvino/runtime/intel_gpu/ocl/ocl.hpp"

namespace {

constexpr size_t layers = 6;
constexpr size_t width = 512;  // one f32 weight is exactly the 1 MiB minimum unit
constexpr size_t layer_bytes = width * width * sizeof(float);

ov::AnyMap streaming(uint64_t budget) {
    return {ov::hint::inference_precision(ov::element::f32), {ov::intel_gpu::weights_streaming_budget.name(), budget}};
}

// Every layer has different weights, so a wrong slot content changes the result.
std::shared_ptr<ov::Model> make_model(const std::string& prefix = "model.language_model.layers.") {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, width});
    ov::Output<ov::Node> current = input;
    std::mt19937 gen(7);
    std::uniform_real_distribution<float> dist(-0.08f, 0.08f);
    for (size_t i = 0; i < layers; ++i) {
        std::vector<float> values(width * width);
        for (auto& v : values) {
            v = dist(gen);
        }
        auto weight = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{width, width}, values);
        weight->set_friendly_name(prefix + std::to_string(i) + ".mlp.up_proj.weight");
        auto matmul = std::make_shared<ov::op::v0::MatMul>(current, weight, false, true);
        matmul->set_friendly_name(prefix + std::to_string(i) + ".mlp.up_proj");
        current = std::make_shared<ov::op::v0::Tanh>(matmul);
    }
    auto result = std::make_shared<ov::op::v0::Result>(current);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input}, "weight_streaming_chain");
}

ov::Tensor make_input() {
    ov::Tensor input(ov::element::f32, {1, width});
    for (size_t i = 0; i < width; ++i) {
        input.data<float>()[i] = static_cast<float>(static_cast<int>(i % 17) - 8) / 8.0f;
    }
    return input;
}

std::vector<float> infer(ov::CompiledModel& compiled) {
    auto request = compiled.create_infer_request();
    request.set_input_tensor(make_input());
    for (int i = 0; i < 3; ++i) {  // repeated passes check that the slots are reloaded every time
        request.infer();
    }
    auto output = request.get_output_tensor();
    return {output.data<float>(), output.data<float>() + output.get_size()};
}

bool streaming_available(ov::Core& core) {
    const auto devices = core.get_available_devices();
    return std::find(devices.begin(), devices.end(), "GPU") != devices.end();
}

}  // namespace

#endif  // OV_GPU_WITH_OCL_RT

TEST(weight_streaming_module_key, parses_decoder_layer_ids) {
    using cldnn::weight_streaming::module_key;
    EXPECT_EQ(module_key("self.model.model.language_model.layers.3.mlp.up_proj/aten::linear/MatMul"), "language_model.layers.3.mlp.up_proj");
    EXPECT_EQ(module_key("model.language_model.layers.12.self_attn.q_proj"), "language_model.layers.12.self_attn.q_proj");
    EXPECT_EQ(module_key("fullyconnected:__module.model.layers.0.mlp.down_proj/aten::linear/MatMul"), "model.layers.0.mlp.down_proj");
    EXPECT_EQ(module_key("__module.transformer.h.11.attn.c_attn/aten::addmm/Add"), "transformer.h.11.attn.c_attn");
    EXPECT_EQ(module_key("transformer.blocks.2.ffn.up_proj"), "transformer.blocks.2.ffn.up_proj");
    EXPECT_EQ(module_key("layers.5.attention.wq"), "layers.5.attention.wq");
    EXPECT_EQ(module_key("model.decoder.layers.7/aten::add/Add"), "decoder.layers.7");
    EXPECT_EQ(module_key("fullyconnectedcompressed:MatMul_174_blk.0.ffn_gate"), "blk.0.ffn_gate");
    EXPECT_EQ(module_key("blk.31.attn_q.weight"), "blk.31.attn_q.weight");
    EXPECT_EQ(module_key("model.language_model.embed_tokens/Gather"), "");
    EXPECT_EQ(module_key("lm_head/MatMul"), "");
    EXPECT_EQ(module_key("model.layers_norm.3.weight"), "");
    EXPECT_EQ(module_key("graph.layers.x.weight"), "");
    EXPECT_EQ(module_key("Multiply_1/layers.3.mlp"), "");
}

#ifdef OV_GPU_WITH_OCL_RT

TEST(weight_streaming_model, streamed_matches_resident) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    // Qwen-VL, Llama (optimum export) and GPT-2 style names.
    for (const std::string prefix : {"model.language_model.layers.", "__module.model.layers.", "__module.transformer.h."}) {
        const auto model = make_model(prefix);
        std::vector<float> expected;
        {
            auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
            expected = infer(compiled);
        }
        // 6 MiB of weights, 4 MiB budget: four modules are streamed through two 1 MiB slots.
        auto compiled = core.compile_model(model, "GPU", streaming(4 * layer_bytes));
        const auto streamable = compiled.get_property(ov::intel_gpu::weights_streaming_streamable_bytes);
        EXPECT_GE(streamable, (layers - 1) * layer_bytes) << prefix;
        EXPECT_LE(streamable, layers * layer_bytes) << prefix;
        const auto actual = infer(compiled);
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) << prefix;
    }
}

#    ifdef _WIN32
// Units are written to a file and read back for every pass, either through pinned staging into device slots or
// straight into host slots that the kernels read (the integrated GPU path).
TEST(weight_streaming_model, streamed_from_file_matches_resident) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    const auto dir = std::filesystem::temp_directory_path().string();
    for (const auto& [direct, host] : std::vector<std::pair<bool, uint64_t>>{{false, 0}, {false, 2 * layer_bytes}, {true, 0}}) {
        // weights_streaming_ssd_direct is internal: only the environment sets it.
        _putenv_s("OV_GPU_WEIGHTS_STREAMING_SSD_DIRECT", direct ? "1" : "");
        std::shared_ptr<void> restore(nullptr, [](void*) {
            _putenv_s("OV_GPU_WEIGHTS_STREAMING_SSD_DIRECT", "");
        });
        for (const uint64_t budget : {4 * layer_bytes, 3 * layer_bytes + layer_bytes / 8}) {
            auto config = streaming(budget);
            config.insert(ov::intel_gpu::weights_streaming_ssd_dir(dir));
            config.insert(ov::intel_gpu::weights_streaming_host_budget(host));
            auto compiled = core.compile_model(model, "GPU", config);
            const auto actual = infer(compiled);
            ASSERT_EQ(actual.size(), expected.size());
            EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)))
                << "direct " << direct << " host " << host << " budget " << budget;
            // The export reads the streamed weights back from the file; the import streams them again or keeps them resident.
            std::stringstream blob;
            compiled.export_model(blob);
            for (const bool to_file : {true, false}) {
                std::stringstream stream(blob.str());
                auto import_config = streaming(budget);
                if (to_file) {
                    import_config.insert(ov::intel_gpu::weights_streaming_ssd_dir(dir));
                }
                auto imported = core.import_model(stream, "GPU", import_config);
                const auto reimported = infer(imported);
                EXPECT_EQ(0, std::memcmp(reimported.data(), expected.data(), reimported.size() * sizeof(float)))
                    << "import to_file " << to_file << " direct " << direct << " host " << host << " budget " << budget;
            }
        }
    }
}

TEST(weight_streaming_model, missing_ssd_dir_is_an_error) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto missing = std::filesystem::temp_directory_path() / "ov_gpu_ws_no_such_directory";
    std::filesystem::remove_all(missing);
    auto config = streaming(4 * layer_bytes);
    config.insert(ov::intel_gpu::weights_streaming_ssd_dir(missing.string()));
    try {
        core.compile_model(make_model(), "GPU", config);
        FAIL() << "compile_model must reject a missing directory";
    } catch (const ov::Exception& e) {
        EXPECT_NE(std::string(e.what()).find("GPU_WEIGHTS_STREAMING_SSD_DIR"), std::string::npos) << e.what();
    }
}

// With a cache directory the first compile exports the blob and the second one imports it, both streaming from a file.
TEST(weight_streaming_model, streamed_from_file_with_cache_dir) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    const auto temp = std::filesystem::temp_directory_path();
    const auto cache_dir = temp / ("ov_gpu_ws_cache_" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(cache_dir);
    std::shared_ptr<void> cleanup(nullptr, [&](void*) {
        std::filesystem::remove_all(cache_dir);
    });
    auto config = streaming(4 * layer_bytes);
    config.insert(ov::cache_dir(cache_dir.string()));
    config.insert(ov::intel_gpu::weights_streaming_ssd_dir(temp.string()));
    for (const bool from_cache : {false, true}) {
        auto compiled = core.compile_model(model, "GPU", config);
        EXPECT_EQ(compiled.get_property(ov::loaded_from_cache), from_cache);
        const auto actual = infer(compiled);
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) << "from cache " << from_cache;
        if (from_cache) {
            // Weights read from the cache file are exported again from there.
            std::stringstream blob;
            compiled.export_model(blob);
            auto imported = core.import_model(blob, "GPU", streaming(4 * layer_bytes));
            const auto reimported = infer(imported);
            EXPECT_EQ(0, std::memcmp(reimported.data(), expected.data(), reimported.size() * sizeof(float)));
        }
    }
}
#    endif

TEST(weight_streaming_model, export_import_keeps_streaming) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    std::stringstream blob;
    {
        auto compiled = core.compile_model(model, "GPU", streaming(4 * layer_bytes));
        compiled.export_model(blob);
    }
    auto imported = core.import_model(blob, "GPU");
    const auto actual = infer(imported);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
}

// The budget is not part of the cache key: a blob is imported under another budget and the streamed modules are chosen again.
TEST(weight_streaming_model, import_replans_for_the_budget) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    auto export_blob = [&](const ov::AnyMap& config) {
        std::stringstream blob;
        auto compiled = core.compile_model(model, "GPU", config);
        compiled.export_model(blob);
        return blob.str();
    };
    auto check = [&](const std::string& blob, uint64_t budget) {
        std::stringstream stream(blob);
        auto imported = core.import_model(stream, "GPU", streaming(budget));
        const auto actual = infer(imported);
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) << "budget " << budget;
    };

    const auto streamed_blob = export_blob(streaming(4 * layer_bytes));
    check(streamed_blob, 8 * layer_bytes);  // everything fits: all modules return to device memory
    check(streamed_blob, 4 * layer_bytes);  // same plan as at export
    // More modules streamed than at export; a bit above 3 MiB because the minimum for 5 streamed modules is slightly over it.
    check(streamed_blob, 3 * layer_bytes + layer_bytes / 8);
    EXPECT_ANY_THROW({
        std::stringstream stream(streamed_blob);
        core.import_model(stream, "GPU", streaming(layer_bytes));  // below two slots
    });

    const auto resident_blob = export_blob({ov::hint::inference_precision(ov::element::f32)});
    check(resident_blob, 4 * layer_bytes);  // a blob without streaming is streamed on import
}

TEST(weight_streaming_model, budget_too_small_is_an_error) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::string message;
    try {
        core.compile_model(model, "GPU", streaming(layer_bytes));
    } catch (const std::exception& e) {
        message = e.what();
    }
    // The message names the smallest budget that works; compiling with it has to succeed.
    const std::string marker = "at least ";
    const auto pos = message.find(marker);
    ASSERT_NE(pos, std::string::npos) << message;
    const uint64_t min_budget = std::stoull(message.substr(pos + marker.size()));
    EXPECT_GE(min_budget, 2 * layer_bytes);  // two slots of one module
    EXPECT_NO_THROW(core.compile_model(model, "GPU", streaming(min_budget)));
    EXPECT_ANY_THROW(core.compile_model(model, "GPU", streaming(min_budget - min_budget / 50)));
}

TEST(weight_streaming_model, reports_streamable_bytes_and_min_budget) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    auto compiled = core.compile_model(make_model(), "GPU", streaming(8 * layer_bytes));
    const auto streamable = compiled.get_property(ov::intel_gpu::weights_streaming_streamable_bytes);
    EXPECT_GE(streamable, (layers - 1) * layer_bytes);
    EXPECT_LE(streamable, layers * layer_bytes);
    const uint64_t min_budget = compiled.get_property(ov::intel_gpu::weights_streaming_min_budget);
    EXPECT_GE(min_budget, 2 * layer_bytes);  // two slots of one module
    EXPECT_LT(min_budget, (layers - 1) * layer_bytes);  // far below the total, with or without a resident module
    EXPECT_NO_THROW(core.compile_model(make_model(), "GPU", streaming(min_budget)));
}

TEST(weight_streaming_model, budget_percent_matches_resident) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    for (const uint32_t percent : {0u, 50u, 100u}) {
        auto compiled =
            core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32), ov::intel_gpu::weights_streaming_budget_percent(percent));
        const auto actual = infer(compiled);
        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float))) << "percent " << percent;
    }
    EXPECT_ANY_THROW(core.compile_model(model, "GPU", ov::intel_gpu::weights_streaming_budget_percent(101)));
    EXPECT_ANY_THROW(
        core.compile_model(model, "GPU", ov::intel_gpu::weights_streaming_budget(4 * layer_bytes), ov::intel_gpu::weights_streaming_budget_percent(50)));
}

TEST(weight_streaming_model, throughput_falls_back_to_one_stream) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    auto config = streaming(4 * layer_bytes);
    config.insert(ov::num_streams(2));
    auto compiled = core.compile_model(model, "GPU", config);
    EXPECT_EQ(compiled.get_property(ov::num_streams).num, 1);
    const auto actual = infer(compiled);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
}

TEST(weight_streaming_model, out_of_order_external_queue_disables_streaming) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    auto default_context = core.get_default_context("GPU").as<ov::intel_gpu::ocl::ClContext>();
    cl::Context cl_context(default_context.get(), true);
    const auto devices = cl_context.getInfo<CL_CONTEXT_DEVICES>();
    ASSERT_EQ(devices.size(), 1u);
    cl::CommandQueue queue(cl_context, devices.front(), CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE);
    auto external_context = ov::intel_gpu::ocl::ClContext(core, queue());
    // An out-of-order queue also disables oneDNN, so the reference runs on the same queue.
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, external_context, ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    auto compiled = core.compile_model(model, external_context, streaming(4 * layer_bytes));
    const auto actual = infer(compiled);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
}

// Exporting a streamed model is only supported with OPTIMIZE_SPEED, so OPTIMIZE_SIZE keeps all weights resident.
TEST(weight_streaming_model, optimize_size_cache_disables_streaming) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    auto config = streaming(4 * layer_bytes);
    config.insert(ov::cache_mode(ov::CacheMode::OPTIMIZE_SIZE));
    auto compiled = core.compile_model(model, "GPU", config);
    std::stringstream blob;
    EXPECT_NO_THROW(compiled.export_model(blob));
    const auto actual = infer(compiled);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
}

TEST(weight_streaming_model, host_model_reads_layers_in_place) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model();
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    // Several streams would be rejected if the host constants were bound to streaming slots.
    auto compiled = core.compile_model(model,
                                       "GPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::num_streams(2),
                                       ov::intel_gpu::weights_streaming_host_model_match("up_proj"));
    EXPECT_EQ(compiled.get_property(ov::intel_gpu::weights_streaming_streamable_bytes), 0u);
    const auto actual = infer(compiled);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
}

// Constants outside decoder layer modules cannot be streamed; the budget is reported as not applied, not as an error.
TEST(weight_streaming_model, budget_without_streamable_modules_is_ignored) {
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = make_model("model.stages.");
    std::vector<float> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));
        expected = infer(compiled);
    }
    auto compiled = core.compile_model(model, "GPU", streaming(layer_bytes));
    const auto actual = infer(compiled);
    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(0, std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(float)));
}

// Optional: compares a real stateful language model with and without streaming over a prefill and five decode steps.
// Set OV_GPU_WS_TEST_MODEL to the IR xml and OV_GPU_WS_TEST_BUDGET to the budget in bytes or a percentage (e.g. 50%).
TEST(weight_streaming_model, real_language_model_matches_resident) {
    const char* xml = std::getenv("OV_GPU_WS_TEST_MODEL");
    const char* budget = std::getenv("OV_GPU_WS_TEST_BUDGET");
    if (!xml || !*xml || !budget || !*budget) {
        GTEST_SKIP() << "Set OV_GPU_WS_TEST_MODEL and OV_GPU_WS_TEST_BUDGET";
    }
    ov::Core core;
    if (!streaming_available(core)) {
        GTEST_SKIP() << "Weight streaming needs a GPU";
    }
    const auto model = core.read_model(xml);
    // Qwen3.5-VL language models take inputs_embeds and 3D position_ids; text-only models (e.g. Llama) take input_ids;
    // models built by the GGUF frontend are stateless with explicit KV cache inputs (cache_k_l<N>, cache_v_l<N>).
    const auto inputs = model->inputs();
    auto has_input = [&](const std::string& name) {
        return std::any_of(inputs.begin(), inputs.end(), [&](const ov::Output<ov::Node>& input) {
            return input.get_names().count(name) != 0;
        });
    };
    const bool embeds_input = has_input("inputs_embeds");
    const bool gguf_graph = has_input("inp_tokens");
    const size_t hidden = embeds_input ? model->input("inputs_embeds").get_partial_shape()[2].get_length() : 0;
    auto run = [&](ov::CompiledModel& compiled) {
        auto request = compiled.create_infer_request();
        std::vector<std::vector<uint8_t>> outputs;
        for (size_t step = 0; step < 6; ++step) {
            const size_t count = step == 0 ? 3 : 1;
            const size_t position = step == 0 ? 0 : step + 2;
            if (gguf_graph) {
                const size_t length = position + count;
                auto fill_i32 = [&](const std::string& name, const std::function<int32_t(size_t)>& value) {
                    ov::Tensor tensor(ov::element::i32, {1, 1, 1, count});
                    for (size_t i = 0; i < count; ++i) {
                        tensor.data<int32_t>()[i] = value(i);
                    }
                    request.set_tensor(name, tensor);
                };
                fill_i32("inp_tokens", [&](size_t i) {
                    return static_cast<int32_t>(1000 + (position + i) * 7919 % 20000);
                });
                fill_i32("inp_pos", [&](size_t i) {
                    return static_cast<int32_t>(position + i);
                });
                fill_i32("inp_kv_idx", [&](size_t i) {
                    return static_cast<int32_t>(position + i);
                });
                fill_i32("inp_out_ids", [&](size_t i) {
                    return static_cast<int32_t>(i);
                });
                ov::Tensor mask(ov::element::f32, {1, 1, count, length});
                for (size_t q = 0; q < count; ++q) {
                    for (size_t k = 0; k < length; ++k) {
                        mask.data<float>()[q * length + k] = k <= position + q ? 0.0f : -std::numeric_limits<float>::infinity();
                    }
                }
                request.set_tensor("self_kq_mask", mask);
                ov::Tensor lengths(ov::element::i64, {1});
                lengths.data<int64_t>()[0] = static_cast<int64_t>(count);
                request.set_tensor("token_len_per_seq", lengths);
                // Each step starts from an empty cache; the comparison only needs identical inputs in both runs.
                for (const auto& input : compiled.inputs()) {
                    const auto& name = input.get_any_name();
                    if (name.rfind("cache_", 0) == 0) {
                        const auto shape = input.get_partial_shape();
                        ov::Tensor cache(input.get_element_type(),
                                         {1, length, static_cast<size_t>(shape[2].get_length()), static_cast<size_t>(shape[3].get_length())});
                        std::memset(cache.data(), 0, cache.get_byte_size());
                        request.set_tensor(name, cache);
                    }
                }
                request.infer();
                for (const auto& output : compiled.outputs()) {
                    const auto tensor = request.get_tensor(output);
                    const auto* bytes = static_cast<const uint8_t*>(tensor.data());
                    outputs.emplace_back(bytes, bytes + tensor.get_byte_size());
                }
                continue;
            }
            ov::Tensor mask(ov::element::i64, {1, position + count});
            std::fill_n(mask.data<int64_t>(), position + count, 1);
            if (embeds_input) {
                ov::Tensor embeds(ov::element::f32, {1, count, hidden});
                for (size_t i = 0; i < count * hidden; ++i) {
                    embeds.data<float>()[i] = static_cast<float>(static_cast<int>((i + position * 13) % 97) - 48) / 64.0f;
                }
                ov::Tensor positions(ov::element::i64, {4, 1, count});
                for (size_t axis = 0; axis < 4; ++axis) {
                    for (size_t i = 0; i < count; ++i) {
                        positions.data<int64_t>()[axis * count + i] = static_cast<int64_t>(position + i);
                    }
                }
                request.set_tensor("inputs_embeds", embeds);
                request.set_tensor("position_ids", positions);
            } else {
                ov::Tensor ids(ov::element::i64, {1, count});
                ov::Tensor positions(ov::element::i64, {1, count});
                for (size_t i = 0; i < count; ++i) {
                    ids.data<int64_t>()[i] = static_cast<int64_t>(1000 + (position + i) * 7919 % 20000);
                    positions.data<int64_t>()[i] = static_cast<int64_t>(position + i);
                }
                request.set_tensor("input_ids", ids);
                request.set_tensor("position_ids", positions);
            }
            ov::Tensor beam(ov::element::i32, {1});
            beam.data<int32_t>()[0] = 0;
            request.set_tensor("attention_mask", mask);
            request.set_tensor("beam_idx", beam);
            request.infer();
            auto output = request.get_output_tensor();
            const auto* bytes = static_cast<const uint8_t*>(output.data());
            outputs.emplace_back(bytes, bytes + output.get_byte_size());
        }
        return outputs;
    };
    std::vector<std::vector<uint8_t>> expected;
    {
        auto compiled = core.compile_model(model, "GPU", ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY));
        expected = run(compiled);
    }
    // The budget is in bytes, or a percentage of the streamable weights with a trailing '%'.
    std::string value = budget;
    ov::AnyMap config{ov::hint::performance_mode(ov::hint::PerformanceMode::LATENCY)};
    if (value.back() == '%') {
        value.pop_back();
        config.insert(ov::intel_gpu::weights_streaming_budget_percent(static_cast<uint32_t>(std::stoul(value))));
    } else {
        config.insert(ov::intel_gpu::weights_streaming_budget(std::stoull(value)));
    }
    // With OV_GPU_WS_TEST_CACHE_DIR the model is compiled twice, the second time from the cache blob.
    const char* cache_dir = std::getenv("OV_GPU_WS_TEST_CACHE_DIR");
    if (cache_dir && *cache_dir) {
        core.set_property(ov::cache_dir(cache_dir));
    }
    for (size_t pass = 0; pass < (cache_dir && *cache_dir ? 2u : 1u); ++pass) {
        auto compiled = core.compile_model(model, "GPU", config);
        std::cout << "pass=" << pass << " from_cache=" << compiled.get_property(ov::loaded_from_cache)
                  << " streamable_bytes=" << compiled.get_property(ov::intel_gpu::weights_streaming_streamable_bytes)
                  << " min_budget=" << compiled.get_property(ov::intel_gpu::weights_streaming_min_budget) << std::endl;
        const auto actual = run(compiled);
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t step = 0; step < expected.size(); ++step) {
            EXPECT_TRUE(actual[step] == expected[step]) << "pass " << pass << " step " << step;
        }
    }
}

#endif  // OV_GPU_WITH_OCL_RT
