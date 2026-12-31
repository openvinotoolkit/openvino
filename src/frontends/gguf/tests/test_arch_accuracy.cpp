// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "builder/api/metadata_store.hpp"
#include "builder/arch/decoder_builder.hpp"
#include "builder/arch/dspark_builder.hpp"
#include "builder/arch/inkling_builder.hpp"
#include "builder/arch_registry.hpp"
#include "builder/decoder_config.hpp"
#include "builder/decoder_metadata.hpp"
#include "builder/gguf_builder_decoder.hpp"
#include "builder/gguf_graph.hpp"
#include "builder/graph_emitter.hpp"
#include "cnpy.h"
#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "gtest/gtest.h"
#include "helper_ops/gguf_constant.hpp"
#include "model_contract.hpp"
#include "op_table.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/preprocess/pre_post_process.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/frontend/extension/conversion.hpp"
#include "openvino/frontend/extension/decoder_transformation.hpp"
#include "openvino/frontend/gguf/adapt_mmproj_to_genai.hpp"
#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/frontend/gguf/extension/architecture.hpp"
#include "openvino/frontend/gguf/extension/genai.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "openvino/frontend/gguf/make_stateful.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather_elements.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/moe.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/sparse_attention.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/openvino.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/util/common_util.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "quant/gguf.hpp"
#include "transformations/common_optimizations/moe_op_fusion.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/fp16_compression/align_mixed_fp32_fp16_types.hpp"
#include "transformations/fp16_compression/mark_subgraphs_to_keep_in_mixed_precision.hpp"
#include "utils.hpp"

namespace {
class GGUFArchitectureAccuracy : public ::testing::TestWithParam<const char*> {};

// Runs the fixture's token steps through an adapted qwen4exp MTP draft (fed hidden_input_*) or
// target and compares the last logits row and every last_hidden_state row with the oracle. The
// graphs keep extension ops (GatherMatmul, GatedDeltaNet) that IR cannot deserialize.
void expect_qwen4exp_mtp_steps(const cnpy::npz_t& arrays,
                               std::shared_ptr<ov::Model> model,
                               const std::shared_ptr<ov::Model>& lookup_model,
                               bool draft,
                               bool hidden) {
    const std::string logits_key = draft ? "logits_" : "target_logits_";
    const std::string hidden_key = draft ? "hidden_output_" : "target_hidden_";
    ov::pass::ConvertPrecision(ov::element::Type_t::f16, ov::element::Type_t::f32).run_on_model(model);
    for (const auto& operation : model->get_ops()) {
        for (const auto& output : operation->outputs())
            EXPECT_NE(output.get_element_type(), ov::element::f16) << operation->get_friendly_name();
    }
    const auto width = static_cast<int64_t>(ov_gguf_test::npz_array(arrays, hidden_key + "0").shape[2]);
    const auto vocab = ov_gguf_test::npz_array(arrays, logits_key + "0").shape[2];
    if (draft)
        EXPECT_EQ(model->input("hidden_states").get_partial_shape(), (ov::PartialShape{-1, -1, width}));
    else
        EXPECT_THROW(model->input("hidden_states"), ov::Exception);
    if (!hidden)
        EXPECT_EQ(model->outputs().size(), 1);
    else
        EXPECT_EQ(model->output(draft ? "next_hidden_states" : "last_hidden_state").get_partial_shape(),
                  (ov::PartialShape{-1, -1, width}));
    EXPECT_EQ(model->input("position_ids").get_partial_shape(), (ov::PartialShape{-1, -1}));
    ov::Core core;
    const auto compile = [&](const std::shared_ptr<ov::Model>& graph) {
        return core
            .compile_model(graph,
                           "CPU",
                           ov::hint::inference_precision(ov::element::f32),
                           ov::hint::dynamic_quantization_group_size(0),
                           ov::hint::kv_cache_precision(ov::element::f32))
            .create_infer_request();
    };
    auto request = compile(model);
    for (const auto& state : request.query_state()) {
        const auto type = state.get_state().get_element_type();
        if (type.is_real()) {
            EXPECT_EQ(type, ov::element::f32);
        }
    }
    ov::InferRequest lookup;
    if (lookup_model)
        lookup = compile(lookup_model);
    const auto inputs = model->inputs();
    const bool has_ids = std::any_of(inputs.begin(), inputs.end(), [](const auto& input) {
        return input.get_names().count("input_ids") > 0;
    });
    int64_t offset = 0;
    for (size_t step = 0; step < 3; ++step) {
        SCOPED_TRACE(step);
        const auto length = ov_gguf_test::npz_array(arrays, hidden_key + std::to_string(step)).shape[1];
        ov::Tensor ids(ov::element::i64, {1, length}), positions(ov::element::i64, {1, length});
        ov::Tensor mask(ov::element::i64, {1, static_cast<size_t>(offset) + length});
        ov::Tensor beam(ov::element::i32, {1});
        beam.data<int32_t>()[0] = 0;
        std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
        for (size_t i = 0; i < length; ++i) {
            ids.data<int64_t>()[i] = offset + i + 1;
            positions.data<int64_t>()[i] = offset + i;
        }
        if (lookup) {
            lookup.set_tensor("input_ids", ids);
            lookup.infer();
            request.set_tensor("inputs_embeds", lookup.get_tensor("inputs_embeds"));
        }
        // qwen4exp keeps its n-gram lookup in the text-embedding model, so it still reads input_ids.
        if (has_ids)
            request.set_tensor("input_ids", ids);
        if (draft) {
            const auto& hidden = ov_gguf_test::npz_array(arrays, "hidden_input_" + std::to_string(step));
            request.set_tensor("hidden_states", ov::Tensor(ov::element::f32, hidden.shape, hidden.data<float>()));
        }
        request.set_tensor("attention_mask", mask);
        request.set_tensor("position_ids", positions);
        request.set_tensor("beam_idx", beam);
        request.infer();
        std::vector<std::pair<std::string, std::string>> outputs{{"logits", logits_key}};
        if (hidden)
            outputs.emplace_back(draft ? "next_hidden_states" : "last_hidden_state", hidden_key);
        for (const auto& [output, key] : outputs) {
            SCOPED_TRACE(output);
            const auto& expected = ov_gguf_test::npz_array(arrays, key + std::to_string(step));
            const auto actual = request.get_tensor(output);
            const bool logits = output == "logits";
            const ov::Shape shape = logits ? ov::Shape{1, length, vocab} : expected.shape;
            ASSERT_EQ(actual.get_shape(), shape);
            // The oracle stores only last-token logits; compare that position.
            const auto values =
                logits ? ov_gguf_test::last_position_logits(actual)
                       : std::vector<float>(actual.data<const float>(), actual.data<const float>() + actual.get_size());
            const auto* reference = expected.data<float>() + (logits ? expected.num_vals - vocab : 0);
            ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(values.data(), reference, values.size()), 1e-5);
        }
        offset += length;
    }
}

void check_gemma3n_magnitudes(bool gpu) {
    using namespace ov::frontend::gguf;
    ov::Core core;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/gemma3n.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    detail::MetadataStore store{std::get<0>(loaded)};
    const auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox);
    detail::WeightStore tensors{std::get<1>(loaded)};
    const BuildContext context{GgufMetadata(store), parameters.architecture, &tensors};

    for (const std::string scenario : {"altup_proj", "altup_unembd", "sparsity"}) {
        SCOPED_TRACE(scenario);
        const auto graph = DecoderBuilder(context, parameters).build();
        const auto& values = *graph->values;
        const bool sparsity = scenario == "sparsity";
        const auto output_name = sparsity ? "blk.0.sparse_gate" : scenario + ".rescale";
        ov::OutputVector outputs{values.at(output_name)};
        if (sparsity)
            outputs.push_back(values.at("blk.0.sparsity.deviation"));
        ov::ParameterVector inputs;
        const auto replace_input = [&](const std::shared_ptr<ov::Node>& original, const std::string& name) {
            auto input =
                std::make_shared<ov::op::v0::Parameter>(ov::element::f32, original->get_output_partial_shape(0));
            input->set_friendly_name(name);
            input->output(0).set_names({name});
            ov::replace_node(original, input);
            inputs.push_back(input);
        };
        if (sparsity) {
            replace_input(values.at("blk.0.sparsity.delta").get_node()->input_value(0).get_node_shared_ptr(), "x");
        } else {
            replace_input(values.at(scenario + ".rescale.input").get_node_shared_ptr(), "x");
            const auto scaled = values.at(scenario + ".target_magnitude").get_node()->input_value(0);
            replace_input(scaled.get_node()->input_value(0).get_node_shared_ptr(), "target");
        }
        auto model = std::make_shared<ov::Model>(outputs, inputs);
        std::vector<ov::Tensor> data;
        for (const auto& input : inputs) {
            ov::Shape shape;
            for (const auto& dim : input->get_partial_shape())
                shape.push_back(dim.is_dynamic() ? 2 : static_cast<size_t>(dim.get_length()));
            ASSERT_EQ(shape.size(), 4);
            data.emplace_back(ov::element::f32, shape);
        }
        auto& x = data[0];
        const auto width = x.get_shape().back();
        ASSERT_GT(width, 1);
        for (size_t i = 0; i < x.get_size(); ++i)
            x.data<float>()[i] =
                sparsity ? (i % width == 0 ? 900.f : -200.f) : (i % 2 ? -360.f - float(i % 23) : 320.f + float(i % 29));
        if (!sparsity) {
            auto& target = data[1];
            ASSERT_EQ(x.get_shape()[0], 1);
            ASSERT_EQ(target.get_shape()[0], 1);
            ASSERT_EQ(target.get_shape()[1], 1);
            ASSERT_EQ(target.get_shape()[2], x.get_shape()[2]);
            ASSERT_EQ(target.get_shape()[3], width);
            for (size_t i = 0; i < target.get_size(); ++i)
                target.data<float>()[i] = 400.f + float(i % 37);
        }
        auto cpu =
            core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
        for (size_t i = 0; i < data.size(); ++i)
            cpu.set_input_tensor(i, data[i]);
        cpu.infer();
        const auto reference = cpu.get_output_tensor(0);
        ASSERT_EQ(reference.get_size(), x.get_size());
        const auto tokens = x.get_shape()[2];
        for (size_t row = 0; row < x.get_size() / width; ++row) {
            float mean = 0.f;
            if (sparsity) {
                for (size_t col = 0; col < width; ++col)
                    mean += x.data<const float>()[row * width + col];
                mean /= static_cast<float>(width);
            }
            float sum = 0.f;
            float target_sum = 0.f;
            for (size_t col = 0; col < width; ++col) {
                const float value = x.data<const float>()[row * width + col] - mean;
                sum += value * value;
                if (!sparsity) {
                    const float target = data[1].data<const float>()[(row % tokens) * width + col];
                    target_sum += target * target;
                }
            }
            const float deviation = std::sqrt(sum / static_cast<float>(width - 1));
            if (sparsity) {
                EXPECT_NEAR(cpu.get_output_tensor(1).data<const float>()[row], deviation, 0.02f);
            }
            for (size_t col = 0; col < width; ++col) {
                const auto index = row * width + col;
                const float expected =
                    sparsity ? std::max(0.f, x.data<const float>()[index] - mean - 1.6448533535003662f * deviation)
                             : x.data<const float>()[index] * std::sqrt(target_sum / sum);
                EXPECT_NEAR(reference.data<const float>()[index], expected, 0.02f);
            }
        }
        if (!gpu)
            continue;
        auto half_model = model->clone();
        ov::pass::MarkSugraphsToKeepInMixedPrecision().run_on_model(half_model);
        ov::pass::AlignMixedFP32FP16Types().run_on_model(half_model);
        ov::pass::ConvertPrecision({{ov::element::f32, ov::element::f16}}, {}, true, true, true)
            .run_on_model(half_model);
        auto device = core.compile_model(half_model, "GPU", ov::hint::inference_precision(ov::element::f16))
                          .create_infer_request();
        for (size_t i = 0; i < data.size(); ++i) {
            ov::Tensor half(ov::element::f16, data[i].get_shape());
            for (size_t j = 0; j < half.get_size(); ++j)
                half.data<ov::float16>()[j] = data[i].data<const float>()[j];
            device.set_input_tensor(i, half);
        }
        device.infer();
        for (size_t i = 0; i < outputs.size(); ++i) {
            const auto actual = device.get_output_tensor(i);
            const auto expected = cpu.get_output_tensor(i);
            ASSERT_EQ(actual.get_element_type(), ov::element::f16);
            ASSERT_EQ(actual.get_size(), expected.get_size());
            for (size_t j = 0; j < actual.get_size(); ++j) {
                const float value = actual.data<const ov::float16>()[j];
                const float ref = expected.data<const float>()[j];
                EXPECT_TRUE(std::isfinite(value)) << j;
                EXPECT_NEAR(value, ref, 2.f + 0.015f * std::abs(ref)) << j;
            }
        }
    }
}

TEST(GGUFGemma3nMagnitudes, EmittedGraphMatchesF32Reference) {
    check_gemma3n_magnitudes(false);
}

TEST(GGUFGemma3nMagnitudes, EmittedGraphAvoidsF16OverflowOnGPU) {
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device.rfind("GPU", 0) == 0;
        }))
        GTEST_SKIP() << "No GPU device is available";
    const auto capabilities = core.get_property("GPU", ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end())
        GTEST_SKIP() << "GPU does not support FP16";
    check_gemma3n_magnitudes(true);
}

TEST(GGUFGemma3nMagnitudes, SmallF16ValuesRemainFiniteOnGPU) {
    using namespace ov::frontend::gguf;
    ov::Core core;
    const auto devices = core.get_available_devices();
    if (std::none_of(devices.begin(), devices.end(), [](const auto& device) {
            return device.rfind("GPU", 0) == 0;
        }))
        GTEST_SKIP() << "No GPU device is available";
    const auto capabilities = core.get_property("GPU", ov::device::capabilities);
    if (std::find(capabilities.begin(), capabilities.end(), ov::device::capability::FP16) == capabilities.end())
        GTEST_SKIP() << "GPU does not support FP16";

    constexpr size_t width = 2048;
    const float scale = 1.f / std::sqrt(static_cast<float>(width));
    GgufWeightTable weights;
    const auto make_model = [&](ov::element::Type type) {
        GraphEmitter emitter(weights, "test");
        const auto x = emitter.add_input("x", type, {1, 1, -1, width});
        const auto target = emitter.add_input("target", type, {1, 1, -1, width});
        const auto magnitude = emitter.add_op("GGML_OP_L2_NORM", "magnitude", {"x"}, 101, {{"scale", scale}});
        const auto target_magnitude =
            emitter.add_op("GGML_OP_L2_NORM", "target_magnitude", {"target"}, 101, {{"scale", scale}});
        const auto rescaled =
            emitter.add_op("GGML_OP_L2_NORM", "rescaled", {"x", target_magnitude}, 102, {{"scale", scale}});
        return std::make_shared<ov::Model>(ov::OutputVector{emitter.value(magnitude), emitter.value(rescaled)},
                                           ov::ParameterVector{x, target});
    };
    const auto model = make_model(ov::element::f32);
    auto cpu = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    auto half_model = model->clone();
    ov::pass::MarkSugraphsToKeepInMixedPrecision().run_on_model(half_model);
    ov::pass::AlignMixedFP32FP16Types().run_on_model(half_model);
    ov::pass::ConvertPrecision({{ov::element::f32, ov::element::f16}}, {}, true, true, true).run_on_model(half_model);
    std::vector<std::pair<ov::InferRequest, bool>> gpu_requests;
    for (const auto& graph : {half_model, make_model(ov::element::f16)})
        gpu_requests.emplace_back(
            core.compile_model(graph, "GPU", ov::hint::inference_precision(ov::element::f16)).create_infer_request(),
            true);
    gpu_requests.emplace_back(
        core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16)).create_infer_request(),
        false);

    for (const float value : {0.001f, 0.00001f}) {
        SCOPED_TRACE(value);
        const ov::Shape shape{1, 1, 2, width};
        ov::Tensor x32(ov::element::f32, shape), target32(ov::element::f32, shape);
        ov::Tensor x16(ov::element::f16, shape), target16(ov::element::f16, shape);
        for (size_t i = 0; i < x16.get_size(); ++i) {
            x16.data<ov::float16>()[i] = i % 2 ? -value : value;
            target16.data<ov::float16>()[i] = 1.f;
            x32.data<float>()[i] = static_cast<float>(x16.data<ov::float16>()[i]);
            target32.data<float>()[i] = 1.f;
        }
        cpu.set_input_tensor(0, x32);
        cpu.set_input_tensor(1, target32);
        cpu.infer();
        for (auto& [gpu, half] : gpu_requests) {
            SCOPED_TRACE(half ? "f16 inputs" : "f32 inputs");
            gpu.set_input_tensor(0, half ? x16 : x32);
            gpu.set_input_tensor(1, half ? target16 : target32);
            gpu.infer();
            for (size_t output = 0; output < 2; ++output) {
                const auto actual = gpu.get_output_tensor(output);
                const auto expected = cpu.get_output_tensor(output);
                ASSERT_EQ(actual.get_element_type(), half ? ov::element::f16 : ov::element::f32);
                ASSERT_EQ(actual.get_size(), expected.get_size());
                for (size_t i = 0; i < actual.get_size(); ++i) {
                    const float result =
                        half ? static_cast<float>(actual.data<const ov::float16>()[i]) : actual.data<const float>()[i];
                    const float reference = expected.data<const float>()[i];
                    EXPECT_TRUE(std::isfinite(result)) << output << " " << i;
                    EXPECT_NEAR(result, reference, 1e-7f + std::abs(reference) * 0.01f) << output << " " << i;
                }
            }
        }
    }
}

TEST(GGUFGemma3nMagnitudes, MagnitudesUseConversionExtension) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/gemma3n.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    FrontEnd frontend;
    const auto input = frontend.load(temporary.path);
    std::set<std::string> converted;
    const auto original = get_supported_ops().at("GGML_OP_L2_NORM");
    frontend.add_extension(std::make_shared<ov::frontend::ConversionExtension>(
        "GGML_OP_L2_NORM",
        [&](const ov::frontend::NodeContext& context) {
            const auto& gguf_context = dynamic_cast<const NodeContext&>(context);
            auto result = original(gguf_context);
            if (gguf_context.get_op_case() == 101 || gguf_context.get_op_case() == 102) {
                converted.insert(gguf_context.get_name());
                const auto two = ov::op::v0::Constant::create(result[0].get_element_type(), {}, {2.f});
                auto marker = std::make_shared<ov::op::v1::Multiply>(result[0], two);
                marker->set_friendly_name("override." + gguf_context.get_name());
                result[0] = marker;
            }
            return result;
        }));
    const auto model = frontend.convert(input);
    std::set<std::string> reachable;
    for (const auto& node : model->get_ops())
        reachable.insert(node->get_friendly_name());
    for (const auto* name : {"altup_proj.target_magnitude",
                             "altup_proj.rescale",
                             "blk.0.sparsity.deviation",
                             "altup_unembd.target_magnitude",
                             "altup_unembd.rescale"}) {
        EXPECT_EQ(converted.count(name), 1) << name;
        EXPECT_EQ(reachable.count("override." + std::string(name)), 1) << name;
    }
}

TEST(GGUFQwenMtpAccuracy, TargetAndDraftPrefillDecodeMatchGgmlCpu) {
    using namespace ov::frontend::gguf;
    using InputMode = pass::AdaptToGenAI::InputMode;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen35-mtp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::Core core;
    const auto compile = [&](const std::shared_ptr<ov::Model>& graph) {
        return core
            .compile_model(graph,
                           "CPU",
                           ov::hint::inference_precision(ov::element::f32),
                           ov::hint::dynamic_quantization_group_size(0),
                           ov::hint::kv_cache_precision(ov::element::f32))
            .create_infer_request();
    };
    const auto check = [&](std::shared_ptr<ov::Model> model,
                           const std::shared_ptr<ov::Model>& lookup_model,
                           bool mtp,
                           bool hidden) {
        SCOPED_TRACE(mtp ? "draft" : "target");
        // GatedDeltaNet has no IR opset, so only the full-attention draft can round-trip.
        if (mtp)
            model = ov_gguf_test::reload_ir_model(model);
        ov::pass::ConvertPrecision(ov::element::Type_t::f16, ov::element::Type_t::f32).run_on_model(model);
        for (const auto& operation : model->get_ops()) {
            for (const auto& output : operation->outputs())
                EXPECT_NE(output.get_element_type(), ov::element::f16) << operation->get_friendly_name();
        }
        if (mtp) {
            EXPECT_EQ(model->get_variables().size(), 2);
            EXPECT_EQ(model->input("hidden_states").get_partial_shape(), (ov::PartialShape{-1, -1, 32}));
        } else {
            EXPECT_THROW(model->input("hidden_states"), ov::Exception);
        }
        if (hidden)
            EXPECT_NO_THROW(model->output("last_hidden_state"));
        else
            EXPECT_EQ(model->outputs().size(), 1);
        EXPECT_EQ(model->input("position_ids").get_partial_shape(), (ov::PartialShape{-1, -1}));
        auto request = compile(model);
        for (const auto& state : request.query_state())
            EXPECT_EQ(state.get_state().get_element_type(), ov::element::f32);
        ov::InferRequest lookup;
        if (lookup_model)
            lookup = compile(lookup_model);
        int64_t offset = 0;
        for (size_t step = 0; step < 3; ++step) {
            SCOPED_TRACE(step);
            const auto& hidden_input = ov_gguf_test::npz_array(arrays, "hidden_input_" + std::to_string(step));
            const auto length = hidden_input.shape[1];
            ov::Tensor ids(ov::element::i64, {1, length}), positions(ov::element::i64, {1, length});
            ov::Tensor mask(ov::element::i64, {1, static_cast<size_t>(offset) + length});
            ov::Tensor beam(ov::element::i32, {1});
            beam.data<int32_t>()[0] = 0;
            std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
            for (size_t i = 0; i < length; ++i) {
                ids.data<int64_t>()[i] = offset + i + 1;
                positions.data<int64_t>()[i] = offset + i;
            }
            if (lookup) {
                lookup.set_tensor("input_ids", ids);
                lookup.infer();
                request.set_tensor("inputs_embeds", lookup.get_tensor("inputs_embeds"));
            } else {
                request.set_tensor("input_ids", ids);
            }
            if (mtp)
                request.set_tensor("hidden_states",
                                   ov::Tensor(ov::element::f32, hidden_input.shape, hidden_input.data<float>()));
            request.set_tensor("attention_mask", mask);
            request.set_tensor("position_ids", positions);
            request.set_tensor("beam_idx", beam);
            request.infer();
            std::vector<std::pair<const char*, const char*>> outputs{{"logits", mtp ? "logits_" : "target_logits_"}};
            if (hidden)
                outputs.emplace_back("last_hidden_state", mtp ? "hidden_output_" : "target_hidden_");
            for (const auto& [output, key] : outputs) {
                SCOPED_TRACE(output);
                const auto& expected = ov_gguf_test::npz_array(arrays, std::string(key) + std::to_string(step));
                const auto actual = request.get_tensor(output);
                const bool logits = std::string(output) == "logits";
                const ov::Shape shape = logits ? ov::Shape{1, length, 32} : expected.shape;
                ASSERT_EQ(actual.get_shape(), shape);
                // The target oracle stores only last-token logits; compare that position.
                const size_t compared = logits ? 32 : actual.get_size();
                const auto* reference = expected.data<float>() + (expected.num_vals - compared);
                ov_gguf_test::expect_nmse_below(
                    ov_gguf_test::nmse(actual.data<const float>() + (actual.get_size() - compared),
                                       reference,
                                       compared),
                    1e-5);
            }
            offset += length;
        }
    };
    const auto constant_data = [](const std::shared_ptr<ov::Model>& model) {
        std::set<const void*> data;
        for (const auto& operation : model->get_ordered_ops())
            if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(operation);
                constant && constant->get_byte_size() >= 256)
                data.insert(constant->get_data_ptr());
        return data;
    };
    for (const auto& [mode, component, stateful_extension] :
         {std::tuple{InputMode::IDS_TO_LOGITS, std::string{}, false},
          {InputMode::EMBEDS_TO_LOGITS_TEXT, std::string{}, false},
          {InputMode::IDS_TO_LOGITS, std::string{"mtp"}, false},
          {InputMode::EMBEDS_TO_LOGITS_TEXT, std::string{"mtp"}, false},
          {InputMode::IDS_TO_LOGITS, std::string{"mtp"}, true},
          {InputMode::EMBEDS_TO_LOGITS_TEXT, std::string{"mtp"}, true}}) {
        SCOPED_TRACE(static_cast<int>(mode));
        SCOPED_TRACE(component);
        SCOPED_TRACE(stateful_extension);
        FrontEnd frontend;
        if (stateful_extension)
            frontend.add_extension(
                std::make_shared<ov::frontend::DecoderTransformationExtension>(pass::GGUFMakeStateful()));
        auto models =
            adapt_to_genai(frontend.convert(frontend.load(temporary.path, LoadOptions{!component.empty()})), {mode});
        const auto model = models.at("language");
        const auto draft_it = models.find("mtp_draft");
        const auto draft = draft_it == models.end() ? nullptr : draft_it->second;
        const auto lookup_it = models.find("text_embeddings");
        const auto lookup = lookup_it == models.end() ? nullptr : lookup_it->second;
        ASSERT_EQ(draft != nullptr, !component.empty());
        if (draft && mode == InputMode::IDS_TO_LOGITS) {
            // Both lookups read one token embedding buffer instead of unpacking it twice.
            const auto target_data = constant_data(model);
            const auto draft_data = constant_data(draft);
            EXPECT_TRUE(std::any_of(draft_data.begin(), draft_data.end(), [&](const void* data) {
                return target_data.count(data) != 0;
            }));
        }
        check(model, lookup, false, draft != nullptr);
        // In embeddings mode the draft consumes the target's lookup model.
        if (draft)
            check(draft, lookup, true, true);
    }
}

TEST(GGUFQwenMtpAccuracy, DraftRejectsMalformedNextNKvProjection) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen35-mtp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    detail::MetadataStore store{std::get<0>(loaded)};
    auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Interleaved);
    auto& kv_heads = parameters.dimensions.kv_heads_per_layer;
    if (kv_heads.empty())
        kv_heads.assign(parameters.dimensions.layers, static_cast<uint32_t>(parameters.dimensions.kv_heads));
    kv_heads.pop_back();
    auto& weights = std::get<1>(loaded);
    const auto key = "blk." + std::to_string(parameters.dimensions.layers - 1) + ".attn_k.weight";
    weights.at(key).shape[0] = parameters.dimensions.head_size + 1;
    detail::WeightStore tensors{weights};
    const BuildContext context{GgufMetadata(store), parameters.architecture, &tensors, nullptr, "mtp"};
    OV_EXPECT_THROW(DecoderBuilder(context, parameters).build(),
                    ov::Exception,
                    testing::HasSubstr("invalid NextN KV head dimensions"));
}

TEST(GGUFQwenMtpAccuracy, TargetGraphsDoNotDependOnNextNMetadata) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen35-mtp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    detail::MetadataStore store{std::get<0>(loaded)};
    const auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Interleaved);
    auto target_only = parameters;
    target_only.dimensions.layers -= target_only.hybrid.nextn_layers;
    target_only.hybrid.nextn_layers = 0;
    detail::WeightStore tensors{std::get<1>(loaded)};
    for (const auto& component : {std::string{}, std::string{"mtp"}}) {
        SCOPED_TRACE(component);
        const BuildContext context{GgufMetadata(store), parameters.architecture, &tensors, nullptr, component};
        const auto with_nextn = DecoderBuilder(context, parameters).build();
        const auto without_nextn = DecoderBuilder(context, target_only).build();
        EXPECT_EQ(with_nextn->mtp_draft != nullptr, !component.empty());
        EXPECT_EQ(without_nextn->mtp_draft, nullptr);
        EXPECT_EQ(with_nextn->model_output_names, without_nextn->model_output_names);
        EXPECT_EQ(with_nextn->model_contract.sequence_outputs,
                  component.empty() ? std::vector<std::string>{} : std::vector<std::string>{"last_hidden_state"});
        EXPECT_EQ(with_nextn->model_contract.sequence_outputs, without_nextn->model_contract.sequence_outputs);
        ASSERT_EQ(with_nextn->nodes.size(), without_nextn->nodes.size());
        for (size_t i = 0; i < with_nextn->nodes.size(); ++i) {
            const auto& actual = with_nextn->nodes[i];
            const auto& reference = without_nextn->nodes[i];
            EXPECT_EQ(actual.name, reference.name);
            EXPECT_EQ(actual.op_type, reference.op_type);
            EXPECT_EQ(actual.input_names, reference.input_names);
            EXPECT_EQ(actual.op_case, reference.op_case);
        }
    }
}

TEST(GGUFQwen4ExpMtpAccuracy, TargetAndDraftPrefillDecodeMatchGgmlCpu) {
    using namespace ov::frontend::gguf;
    using InputMode = pass::AdaptToGenAI::InputMode;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen4exp-mtp.npz");
    const ov_gguf_test::TemporaryGguf full(ov_gguf_test::npz_array(arrays, "model"));
    const ov_gguf_test::TemporaryGguf head(ov_gguf_test::npz_array(arrays, "self_head_model"));
    const auto find = [](const ModelMap& models, const std::string& name) {
        const auto found = models.find(name);
        return found == models.end() ? nullptr : found->second;
    };
    {
        FrontEnd frontend;
        const auto models = adapt_to_genai(frontend.convert(frontend.load(full.path, LoadOptions{true})), {});
        for (const auto& name : {"language", "mtp_draft"})
            if (const auto type = ov_gguf_test::unsupported_sparse_attention_op(models.at(name)); !type.empty())
                GTEST_SKIP() << "The CPU plugin does not support " << type;
    }
    for (const auto mode : {InputMode::IDS_TO_LOGITS, InputMode::EMBEDS_TO_LOGITS_TEXT}) {
        SCOPED_TRACE(static_cast<int>(mode));
        std::shared_ptr<ov::Model> lookup;
        for (const bool mtp : {false, true}) {
            SCOPED_TRACE(mtp);
            FrontEnd frontend;
            const auto models = adapt_to_genai(frontend.convert(frontend.load(full.path, LoadOptions{mtp})), {mode});
            lookup = find(models, "text_embeddings");
            EXPECT_EQ(lookup != nullptr, mode != InputMode::IDS_TO_LOGITS);
            ASSERT_EQ(models.count("mtp_draft"), mtp ? 1 : 0);
            expect_qwen4exp_mtp_steps(arrays, models.at("language"), lookup, false, mtp);
            if (mtp)
                expect_qwen4exp_mtp_steps(arrays, models.at("mtp_draft"), lookup, true, true);
        }
        // An Unsloth-style head file with only the NextN block converts to the same draft alone.
        FrontEnd frontend;
        const auto models = adapt_to_genai(frontend.convert(frontend.load(head.path, LoadOptions{true})), {mode});
        ASSERT_EQ(models.size(), 1);
        expect_qwen4exp_mtp_steps(arrays, models.at("mtp_draft"), lookup, true, true);
    }
}

TEST(GGUFQwen4ExpMtpAccuracy, RejectsHeadsBorrowingTargetTensorsOrLoadedWithoutMtp) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen4exp-mtp.npz");
    const ov_gguf_test::TemporaryGguf shared(ov_gguf_test::npz_array(arrays, "shared_head_model"));
    const ov_gguf_test::TemporaryGguf head(ov_gguf_test::npz_array(arrays, "self_head_model"));
    FrontEnd frontend;
    OV_EXPECT_THROW(frontend.convert(frontend.load(shared.path, LoadOptions{true})),
                    ov::Exception,
                    testing::HasSubstr("borrows token_embd/output from its target"));
    OV_EXPECT_THROW(frontend.convert(frontend.load(head.path)),
                    ov::Exception,
                    testing::HasSubstr("holds only an MTP head"));
}

void register_deferred_decoder(ov::frontend::gguf::FrontEnd& frontend, const std::string& family) {
    using namespace ov::frontend::gguf;
    if (family == "qwen3next" || family == "qwen3next-legacy")
        frontend.add_extension(std::make_shared<ArchitectureExtension>("qwen3next", RopeMode::Neox));
}

class GGUFDraftAdaptation : public ::testing::TestWithParam<const char*> {};

TEST_P(GGUFDraftAdaptation, KeepsBorrowedTargetWeightsWithoutDuplicateParameters) {
    using namespace ov::frontend::gguf;
    const std::string architecture = GetParam();
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + architecture + ".npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& weights = std::get<1>(loaded);
    weights.erase("token_embd.weight");
    weights.erase("output.weight");
    detail::MetadataStore metadata{std::get<0>(loaded)};
    detail::WeightStore tensors{weights};
    const BuildContext context{GgufMetadata(metadata), architecture, &tensors};
    const auto definition = ArchRegistry{}.find(context.metadata);
    ASSERT_TRUE(definition);
    const auto builder = definition->factory(context);
    std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(builder->build());
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<GenAIExtension>(GenAIExtension::InputMode::IDS_TO_LOGITS));
    auto model = frontend.convert(frontend.load(decoder));
    EXPECT_EQ(model->input("gguf.target_token_embedding").get_partial_shape(), (ov::PartialShape{-1, 32}));
    EXPECT_EQ(model->input("gguf.target_lm_head").get_partial_shape(), (ov::PartialShape{-1, 32}));
    std::set<const ov::Node*> parameters;
    for (const auto& parameter : model->get_parameters())
        EXPECT_TRUE(parameters.insert(parameter.get()).second);
    EXPECT_NO_THROW(model->input("input_ids"));
    EXPECT_NO_THROW(model->input("hidden_states"));
}

INSTANTIATE_TEST_SUITE_P(Architectures, GGUFDraftAdaptation, ::testing::Values("dflash", "eagle3"));

TEST(GGUFQwen3TTSAdaptation, NativeHiddenStateContractSurvivesIRReloadAndArchitectureRename) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen3tts.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(pass::GGUFMakeStateful()));
    const auto raw = frontend.convert(frontend.load(temporary.path));
    const auto contract = read_model_contract(raw);
    ASSERT_TRUE(contract.genai);
    ASSERT_EQ(contract.genai->auxiliary_outputs.size(), 1);
    EXPECT_EQ(contract.genai->auxiliary_outputs[0].source_tensor, "qwen3tts.hidden_states");
    EXPECT_EQ(contract.genai->auxiliary_outputs[0].name, "last_hidden_state");
    ASSERT_EQ(raw->output("qwen3tts.hidden_states").get_partial_shape().rank(), 4);
    const auto restored = ov_gguf_test::reload_ir_model(raw);
    ov::Core core;
    restored->set_rt_info(std::string{"unknown-tts-decoder"}, {"gguf_architecture"});
    ASSERT_TRUE(pass::AdaptToGenAI().run_on_model(restored));
    EXPECT_EQ(restored->output("last_hidden_state").get_partial_shape().rank(), 3);
    const auto compile = [&](const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model,
                                  "CPU",
                                  ov::hint::inference_precision(ov::element::f32),
                                  ov::hint::dynamic_quantization_group_size(0),
                                  ov::hint::kv_cache_precision(ov::element::f16),
                                  ov::inference_num_threads(4));
    };
    auto reference = compile(raw).create_infer_request();
    auto adapted = compile(restored).create_infer_request();
    ov::Tensor raw_ids(ov::element::i32, {1, 1, 1, 3}), ids(ov::element::i64, {1, 3});
    ov::Tensor raw_positions(ov::element::i32, {1, 1, 1, 12}), positions(ov::element::i64, {1, 3});
    for (size_t i = 0; i < 3; ++i) {
        raw_ids.data<int32_t>()[i] = static_cast<int32_t>(i + 1);
        ids.data<int64_t>()[i] = static_cast<int64_t>(i + 1);
        positions.data<int64_t>()[i] = static_cast<int64_t>(i);
        for (size_t section = 0; section < 4; ++section)
            raw_positions.data<int32_t>()[section * 3 + i] = section == 3 ? 0 : static_cast<int32_t>(i);
    }
    ov::Tensor raw_mask(ov::element::f32, {1, 1, 3, 3}), mask(ov::element::i64, {1, 3});
    std::fill_n(mask.data<int64_t>(), 3, 1);
    for (size_t query = 0; query < 3; ++query)
        for (size_t key = 0; key < 3; ++key)
            raw_mask.data<float>()[query * 3 + key] = key <= query ? 0.f : -65504.f;
    ov::Tensor count(ov::element::i64, {1}), last_row(ov::element::i32, {1, 1, 1, 1});
    count.data<int64_t>()[0] = 3;
    last_row.data<int32_t>()[0] = 2;
    ov::Tensor beam(ov::element::i32, {1});
    beam.data<int32_t>()[0] = 0;
    reference.set_tensor("inp_tokens", raw_ids);
    reference.set_tensor("inp_pos", raw_positions);
    reference.set_tensor("self_kq_mask", raw_mask);
    if (find_parameter(raw, "token_len_per_seq"))
        reference.set_tensor("token_len_per_seq", count);
    reference.set_tensor("inp_out_ids", last_row);
    reference.set_tensor("beam_idx", beam);
    adapted.set_tensor("input_ids", ids);
    adapted.set_tensor("position_ids", positions);
    adapted.set_tensor("attention_mask", mask);
    adapted.set_tensor("beam_idx", beam);
    reference.infer();
    adapted.infer();
    const auto expected = reference.get_tensor("qwen3tts.hidden_states");
    const auto actual = adapted.get_tensor("last_hidden_state");
    ASSERT_EQ(expected.get_shape().size(), 4);
    ASSERT_EQ(actual.get_shape(), (ov::Shape{expected.get_shape()[0], 3, expected.get_shape()[3]}));
    const auto last = ov_gguf_test::last_position_logits(actual);
    ASSERT_EQ(last.size(), expected.get_size());
    ov_gguf_test::expect_near(
        ov::Tensor(ov::element::f32, expected.get_shape(), const_cast<float*>(last.data())),
        std::vector<float>(expected.data<const float>(), expected.data<const float>() + expected.get_size()));
}

const auto set_tensor = [](ov::InferRequest& request,
                           const char* name,
                           const ov::element::Type& type,
                           const ov::Shape& shape,
                           const auto& values) {
    ov::Tensor tensor(type, shape);
    ASSERT_EQ(tensor.get_size(), values.size()) << name;
    std::memcpy(tensor.data(), values.data(), tensor.get_byte_size());
    request.set_tensor(name, tensor);
};

TEST(GGUFInkling, RejectsInvalidMetadataAndTensorShapes) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/inkling2-loop.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    const auto original = get_gguf_data(temporary.path);
    const auto expect_rejected = [&](const char* key, const auto& value) {
        SCOPED_TRACE(key);
        auto metadata = std::get<0>(original);
        ov::Tensor invalid(ov::element::from<std::decay_t<decltype(value)>>(), {});
        *invalid.data<std::decay_t<decltype(value)>>() = value;
        metadata[std::string("inkling2_loop.") + key] = invalid;
        detail::MetadataStore store{metadata};
        detail::WeightStore tensors{std::get<1>(original)};
        const BuildContext context{GgufMetadata(store), "inkling2_loop", &tensors};
        OV_EXPECT_THROW(make_inkling_builder(context)->build(), ov::Exception, testing::HasSubstr("Inkling"));
    };
    for (const auto& [key, value] : {std::pair{"loop.start", int64_t{0}},
                                     {"loop.start", 3},
                                     {"loop.end", 8},
                                     {"loop.count", 1},
                                     {"loop.count", std::numeric_limits<int32_t>::max()},
                                     {"loop.gate_rank", 0},
                                     {"shortconv.l_cache", 65},
                                     {"attention.value_length", 16},
                                     {"expert_used_count", 5}})
        expect_rejected(key, value);
    for (const auto& [key, value] : {std::pair{"attention.layer_norm_rms_epsilon", 1e39},
                                     {"attention.qk_clip", std::numeric_limits<double>::denorm_min()},
                                     {"activation.situ_beta", 1e-39},
                                     {"attention.log_scale_alpha", 1e39},
                                     {"final_logit_softcapping", 1e39},
                                     {"final_logit_softcapping", 1e-39},
                                     {"expert_weights_scale", -1e39}})
        expect_rejected(key, value);
    auto metadata = std::get<0>(original);
    metadata.erase("inkling2_loop.attention.qk_clip");
    detail::MetadataStore store{metadata};
    auto weights = std::get<1>(original);
    detail::WeightStore tensors{weights};
    const BuildContext context{GgufMetadata(store), "inkling2_loop", &tensors};
    OV_EXPECT_THROW(make_inkling_builder(context)->build(), ov::Exception, testing::HasSubstr("attention.qk_clip"));
    metadata = std::get<0>(original);
    weights["token_embd_norm.weight"] = ov::Tensor(ov::element::f32, {25});
    OV_EXPECT_THROW(make_inkling_builder(context)->build(),
                    ov::Exception,
                    testing::HasSubstr("token_embd_norm.weight"));
}

TEST(GGUFInkling, PaddedVocabularyAndIntegerPositionState) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/inkling2.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    ov::Tensor unpadded(ov::element::u32, {});
    *unpadded.data<uint32_t>() = 29;
    metadata["inkling2.vocab_size_unpadded"] = unpadded;
    detail::MetadataStore store{metadata};
    const auto head = std::get<1>(loaded).at("output.weight");
    // Leading singleton dimensions must not shift the vocabulary axis that the head trim slices.
    for (const size_t leading : {0, 1, 2}) {
        SCOPED_TRACE(leading);
        auto weights = std::get<1>(loaded);
        auto& reshaped = weights.at("output.weight");
        reshaped.shape.insert(reshaped.shape.begin(), leading, 1);
        if (reshaped.data.get_shape() == head.shape) {
            reshaped.data = ov::Tensor(head.data.get_element_type(), reshaped.shape);
            std::memcpy(reshaped.data.data(), head.data.data(), head.data.get_byte_size());
        }
        detail::WeightStore tensors{weights};
        const auto graph = make_inkling_builder({GgufMetadata(store), "inkling2", &tensors})->build();
        FrontEnd frontend;
        frontend.add_extension(std::make_shared<GenAIExtension>());
        std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(graph);
        const auto model = frontend.convert(frontend.load(decoder));
        // GenAI selects the sampled rows before the LM head, so it must reach the head MatMul from the
        // logits through the softcap only.
        auto head_mm = model->output("logits").get_node()->input_value(0).get_node_shared_ptr();
        while (ov::is_type_any_of<ov::op::v1::Multiply, ov::op::v1::Divide, ov::op::v0::Tanh>(head_mm))
            head_mm = head_mm->get_input_node_shared_ptr(0);
        ASSERT_TRUE(ov::is_type<ov::op::v0::MatMul>(head_mm));
        EXPECT_EQ(head_mm->get_output_partial_shape(0)[2], 29);
        ov::Core core;
        auto request = core.compile_model(model,
                                          "CPU",
                                          ov::hint::inference_precision(ov::element::f32),
                                          ov::hint::dynamic_quantization_group_size(0),
                                          ov::inference_num_threads(4))
                           .create_infer_request();
        set_tensor(request, "input_ids", ov::element::i64, {1, 3}, std::vector<int64_t>{1, 2, 3});
        set_tensor(request, "position_ids", ov::element::i64, {1, 3}, std::vector<int64_t>{0, 1, 2});
        set_tensor(request, "attention_mask", ov::element::i64, {1, 3}, std::vector<int64_t>{1, 1, 1});
        set_tensor(request, "beam_idx", ov::element::i32, {1}, std::vector<int32_t>{0});
        request.infer();
        const auto logits = request.get_tensor("logits");
        ASSERT_EQ(logits.get_shape(), (ov::Shape{1, 3, 29}));
        const auto& expected = ov_gguf_test::npz_array(arrays, "logits");
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(ov_gguf_test::last_position_logits(logits).data(), expected.data<float>(), 29),
            1e-5);
        if (leading != 0)
            continue;
        for (auto state : request.query_state())
            state.reset();
        const std::vector<int64_t> large_positions{257, 2049, 16777217};
        set_tensor(request, "position_ids", ov::element::i64, {1, 3}, large_positions);
        request.infer();
        bool found_positions = false;
        for (const auto& state : request.query_state()) {
            if (state.get_name() != "cache_positions")
                continue;
            found_positions = true;
            const auto cached = state.get_state();
            ASSERT_EQ(cached.get_element_type(), ov::element::i32);
            ASSERT_EQ(cached.get_size(), large_positions.size());
            for (size_t i = 0; i < large_positions.size(); ++i)
                EXPECT_EQ(cached.data<const int32_t>()[i], large_positions[i]);
        }
        EXPECT_TRUE(found_positions);
    }
}

// Sources are fixture names with llama.cpp logits, or .gguf paths compared with the stateful CPU model only.
void check_inkling_paged_attention(const std::string& device,
                                   double tolerance,
                                   const std::vector<std::string>& sources) {
    const bool on_cpu = device == "CPU";
    for (const auto& family : sources) {
        SCOPED_TRACE(family);
        const bool has_oracle = family.find(".gguf") == std::string::npos;
        cnpy::npz_t arrays;
        std::optional<ov_gguf_test::TemporaryGguf> temporary;
        if (has_oracle) {
            arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
            temporary.emplace(ov_gguf_test::npz_array(arrays, "model"));
        }
        ov::frontend::gguf::FrontEnd frontend;
        frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
        auto model = frontend.convert(frontend.load(has_oracle ? temporary->path : family));
        auto stateful = model->clone();
        ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model));
        size_t attentions = 0, convolutions = 0;
        std::shared_ptr<ov::op::v0::Convert> first_bias;
        for (const auto& node : model->get_ops()) {
            if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
                ++attentions;
                EXPECT_EQ(pa->get_input_size(), 29);
                if (!first_bias)
                    first_bias = ov::as_type_ptr<ov::op::v0::Convert>(pa->get_input_node_shared_ptr(28));
            }
            convolutions += ov::is_type<ov::op::internal::PagedCausalConv1D>(node);
            EXPECT_FALSE(ov::is_type<ov::op::util::ReadValueBase>(node));
        }
        if (has_oracle) {
            const size_t slots = family == "inkling2" ? 4 : family == "inkling2-loop" ? 10 : 6;
            EXPECT_EQ(attentions, slots);
        }
        EXPECT_EQ(convolutions, attentions * 4);
        EXPECT_TRUE(model->get_sinks().empty());
        ASSERT_TRUE(first_bias);
        ASSERT_EQ(first_bias->get_output_element_type(0), ov::element::f16);
        auto raw_bias = std::make_shared<ov::op::v0::Result>(first_bias->input_value(0));
        raw_bias->output(0).set_names({"test_bias_raw"});
        auto rounded_bias = std::make_shared<ov::op::v0::Result>(first_bias->output(0));
        rounded_bias->output(0).set_names({"test_bias_f16"});
        model->add_results({raw_bias, rounded_bias});

        ov::Core core;
        const ov::AnyMap config{ov::hint::inference_precision(ov::element::f32),
                                ov::hint::kv_cache_precision(ov::element::f16),
                                ov::hint::dynamic_quantization_group_size(0),
                                ov::num_streams(1),
                                ov::inference_num_threads(4)};
        // Off CPU, the reference is the stateful model on the same device and precision: f16 can flip MoE routing.
        const auto device_config = on_cpu ? config : ov::AnyMap{ov::hint::inference_precision(ov::element::f16)};
        auto stateful_compiled = core.compile_model(stateful, device, device_config);
        auto paged_compiled = core.compile_model(model, device, device_config);
        auto first = stateful_compiled.create_infer_request();
        auto second = stateful_compiled.create_infer_request();
        auto paged = paged_compiled.create_infer_request();
        std::map<std::string, ov::Tensor> caches;
        for (const auto& input : paged_compiled.inputs()) {
            const auto name = input.get_any_name();
            if (name.rfind("key_cache.", 0) != 0 && name.rfind("value_cache.", 0) != 0 &&
                name.rfind("conv_state_table.", 0) != 0)
                continue;
            auto shape = input.get_partial_shape();
            shape[0] = name.rfind("conv_state_table.", 0) == 0 ? 4 : 2;
            ASSERT_TRUE(shape.is_static()) << name << ' ' << shape;
            // Kernels update the caches in place, so off CPU they must live in device memory.
            auto cache = on_cpu
                             ? ov::Tensor(input.get_element_type(), shape.to_shape())
                             : paged_compiled.get_context().create_tensor(input.get_element_type(), shape.to_shape());
            paged.set_tensor(name, cache);
            caches.emplace(name, cache);
        }
        ASSERT_EQ(caches.size(), attentions * 2 + convolutions);
        const auto clear_caches = [&]() {
            for (auto& [name, cache] : caches) {
                ov::Tensor zeros(cache.get_element_type(), cache.get_shape());
                std::memset(zeros.data(), 0, zeros.get_byte_size());
                zeros.copy_to(cache);
            }
        };
        clear_caches();

        const auto stateful_infer = [&](ov::InferRequest& request, const std::vector<int64_t>& tokens, int64_t past) {
            std::vector<int64_t> positions(tokens.size());
            std::iota(positions.begin(), positions.end(), past);
            std::vector<int64_t> mask(static_cast<size_t>(past) + tokens.size(), 1);
            set_tensor(request, "input_ids", ov::element::i64, {1, tokens.size()}, tokens);
            set_tensor(request, "position_ids", ov::element::i64, {1, tokens.size()}, positions);
            set_tensor(request, "attention_mask", ov::element::i64, {1, mask.size()}, mask);
            set_tensor(request, "beam_idx", ov::element::i32, {1}, std::vector<int32_t>{0});
            request.infer();
            const auto result = request.get_tensor("logits");
            const auto* end = result.data<const float>() + result.get_size();
            return std::vector<float>(end - result.get_shape().back(), end);
        };
        const cnpy::NpyArray* oracle = has_oracle ? &ov_gguf_test::npz_array(arrays, "logits") : nullptr;
        ASSERT_TRUE(!oracle || oracle->shape.size() == 2);
        const auto vocab =
            oracle ? oracle->shape[1] : stateful_compiled.output("logits").get_partial_shape()[2].get_length();
        const auto run = [&](const std::vector<int64_t>& a,
                             const std::vector<int64_t>& b,
                             int32_t past_a,
                             int32_t past_b,
                             bool swapped,
                             const std::vector<int32_t>& linear_blocks,
                             size_t oracle_step) {
            const auto expected_a = stateful_infer(first, a, past_a);
            const auto expected_b = stateful_infer(second, b, past_b);
            ASSERT_EQ(expected_a.size(), vocab);
            ASSERT_EQ(expected_b.size(), vocab);
            if (oracle)
                ov_gguf_test::expect_nmse_below(
                    ov_gguf_test::nmse(expected_a.data(), oracle->data<float>() + oracle_step * vocab, vocab),
                    1e-5);
            const auto& seq0 = swapped ? b : a;
            const auto& seq1 = swapped ? a : b;
            const auto p0 = swapped ? past_b : past_a;
            const auto p1 = swapped ? past_a : past_b;
            std::vector<int64_t> tokens = seq0;
            tokens.insert(tokens.end(), seq1.begin(), seq1.end());
            std::vector<int64_t> positions;
            for (size_t i = 0; i < seq0.size(); ++i)
                positions.push_back(p0 + static_cast<int64_t>(i));
            for (size_t i = 0; i < seq1.size(); ++i)
                positions.push_back(p1 + static_cast<int64_t>(i));
            const auto total = static_cast<int32_t>(tokens.size());
            set_tensor(paged, "input_ids", ov::element::i64, {tokens.size()}, tokens);
            set_tensor(paged, "position_ids", ov::element::i64, {positions.size()}, positions);
            set_tensor(paged, "past_lens", ov::element::i32, {2}, std::vector<int32_t>{p0, p1});
            set_tensor(paged,
                       "subsequence_begins",
                       ov::element::i32,
                       {3},
                       std::vector<int32_t>{0, static_cast<int32_t>(seq0.size()), total});
            set_tensor(paged,
                       "max_context_len",
                       ov::element::i32,
                       {},
                       std::vector<int32_t>{
                           std::max(p0 + static_cast<int32_t>(seq0.size()), p1 + static_cast<int32_t>(seq1.size()))});
            set_tensor(paged,
                       "block_indices",
                       ov::element::i32,
                       {2},
                       std::vector<int32_t>{swapped ? 1 : 0, swapped ? 0 : 1});
            set_tensor(paged, "block_indices_begins", ov::element::i32, {3}, std::vector<int32_t>{0, 1, 2});
            set_tensor(paged, "la.block_indices", ov::element::i32, {4}, linear_blocks);
            set_tensor(paged, "la.block_indices_begins", ov::element::i32, {3}, std::vector<int32_t>{0, 2, 4});
            set_tensor(paged, "la.past_lens", ov::element::i32, {2}, std::vector<int32_t>{p0, p1});
            set_tensor(paged, "la.cache_interval", ov::element::i32, {2}, std::vector<int32_t>{0, 0});
            ASSERT_NO_THROW(paged.infer());
            const auto actual = paged.get_tensor("logits");
            ASSERT_EQ(actual.get_shape(), (ov::Shape{tokens.size(), 1, vocab}));
            const auto* seq0_logits = actual.data<const float>() + (seq0.size() - 1) * vocab;
            const auto* seq1_logits = actual.data<const float>() + (tokens.size() - 1) * vocab;
            const auto& expected0 = swapped ? expected_b : expected_a;
            const auto& expected1 = swapped ? expected_a : expected_b;
            ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(seq0_logits, expected0.data(), vocab), tolerance);
            ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(seq1_logits, expected1.data(), vocab), tolerance);
            if (oracle)
                ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(swapped ? seq1_logits : seq0_logits,
                                                                   oracle->data<float>() + oracle_step * vocab,
                                                                   vocab),
                                                tolerance);
            if (!on_cpu)
                return;
            const auto before_rounding = paged.get_tensor("test_bias_raw");
            const auto after_rounding = paged.get_tensor("test_bias_f16");
            ASSERT_EQ(before_rounding.get_element_type(), ov::element::f32);
            ASSERT_EQ(after_rounding.get_element_type(), ov::element::f16);
            ASSERT_EQ(before_rounding.get_size(), after_rounding.get_size());
            size_t rounded_values = 0;
            for (size_t i = 0; i < before_rounding.get_size(); ++i) {
                const auto before = before_rounding.data<const float>()[i];
                const auto after = static_cast<float>(after_rounding.data<const ov::float16>()[i]);
                EXPECT_FLOAT_EQ(after, static_cast<float>(ov::float16(before)));
                rounded_values += before != after;
            }
            EXPECT_GT(rounded_values, 0);
        };
        run({1, 2, 3}, {2, 3}, 0, 0, false, {0, 1, 2, 3}, 0);
        run({4}, {5}, 3, 2, true, {3, 2, 1, 0}, 1);
        run({5, 6}, {6}, 4, 3, true, {2, 3, 0, 1}, 2);
        if (on_cpu) {
            for (auto state : first.query_state())
                state.reset();
            for (auto state : second.query_state())
                state.reset();
        } else {
            first = stateful_compiled.create_infer_request();
            second = stateful_compiled.create_infer_request();
        }
        clear_caches();
        run({1, 2, 3}, {2, 3}, 0, 0, false, {0, 1, 2, 3}, 0);
    }
}

TEST(GGUFInkling, PagedAttentionMatchesPackedStatefulDecode) {
#if defined(OPENVINO_ARCH_ARM64)
    GTEST_SKIP() << "ARM64 PagedAttention does not support the FP16 KV caches required by this parity test";
#endif
    check_inkling_paged_attention("CPU", 1e-5, {"inkling2", "inkling2-loop", "inkling2-loop-varying"});
}

// GPU PagedAttention needs head size >= 16, larger than the llama.cpp-oracle fixtures use. The f16 reference
// differs from PagedAttention in rounding and, on random weights, in MoE routing, so the bound is loose.
TEST(GGUFInkling, GpuPagedAttentionMatchesPackedStatefulDecode) {
    const auto* path = std::getenv("OV_GGUF_INKLING_GPU_MODEL");
    if (!path)
        GTEST_SKIP() << "Set OV_GGUF_INKLING_GPU_MODEL to an Inkling GGUF with head size >= 16";
    const auto devices = ov::Core().get_available_devices();
    if (std::find(devices.begin(), devices.end(), "GPU") == devices.end())
        GTEST_SKIP() << "GPU is not available";
    check_inkling_paged_attention("GPU", 1e-1, {path});
}

TEST(GGUFPagedAttention, Qwen3MoeMatchesLlamaCpu) {
#if defined(OPENVINO_ARCH_ARM64)
    GTEST_SKIP() << "ARM64 PagedAttention does not support the FP16 KV caches required by this parity test";
#endif
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen3moe.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    auto model = frontend.convert(frontend.load(temporary.path));
    ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model));
    size_t attentions = 0;
    for (const auto& node : model->get_ops()) {
        if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
            ++attentions;
            EXPECT_EQ(pa->get_input_size(), 29);
        }
    }
    ASSERT_EQ(attentions, 2);
    ASSERT_TRUE(model->get_sinks().empty());

    ov::Core core;
    auto compiled = core.compile_model(model,
                                       "CPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::hint::kv_cache_precision(ov::element::f16),
                                       ov::hint::dynamic_quantization_group_size(0),
                                       ov::num_streams(1),
                                       ov::inference_num_threads(4));
    auto request = compiled.create_infer_request();
    std::vector<ov::Tensor> caches;
    for (const auto& input : compiled.inputs()) {
        const auto name = input.get_any_name();
        if (name.rfind("key_cache.", 0) != 0 && name.rfind("value_cache.", 0) != 0)
            continue;
        auto shape = input.get_partial_shape();
        shape[0] = 1;
        ASSERT_TRUE(shape.is_static()) << name << ' ' << shape;
        ov::Tensor cache(input.get_element_type(), shape.to_shape());
        std::memset(cache.data(), 0, cache.get_byte_size());
        request.set_tensor(name, cache);
        caches.push_back(cache);
    }
    ASSERT_EQ(caches.size(), 2 * attentions);
    set_tensor(request, "block_indices", ov::element::i32, {1}, std::vector<int32_t>{0});
    set_tensor(request, "block_indices_begins", ov::element::i32, {2}, std::vector<int32_t>{0, 1});

    const auto& oracle = ov_gguf_test::npz_array(arrays, "logits");
    ASSERT_EQ(oracle.shape.size(), 2);
    const auto vocab = oracle.shape[1];
    const std::vector<std::vector<int64_t>> schedule{{1, 2, 3}, {4}, {5, 6}};
    ASSERT_EQ(oracle.shape[0], schedule.size());
    for (size_t replay = 0; replay < 2; ++replay) {
        for (auto& cache : caches)
            std::memset(cache.data(), 0, cache.get_byte_size());
        int32_t past = 0;
        const auto steps = replay == 0 ? schedule.size() : size_t{1};
        for (size_t step = 0; step < steps; ++step) {
            const auto& tokens = schedule[step];
            std::vector<int64_t> positions(tokens.size());
            std::iota(positions.begin(), positions.end(), past);
            set_tensor(request, "input_ids", ov::element::i64, {tokens.size()}, tokens);
            set_tensor(request, "position_ids", ov::element::i64, {positions.size()}, positions);
            set_tensor(request, "past_lens", ov::element::i32, {1}, std::vector<int32_t>{past});
            set_tensor(request,
                       "subsequence_begins",
                       ov::element::i32,
                       {2},
                       std::vector<int32_t>{0, static_cast<int32_t>(tokens.size())});
            set_tensor(request,
                       "max_context_len",
                       ov::element::i32,
                       {},
                       std::vector<int32_t>{past + static_cast<int32_t>(tokens.size())});
            request.infer();
            const auto actual = request.get_tensor("logits");
            ASSERT_EQ(actual.get_shape(), (ov::Shape{tokens.size(), 1, vocab}));
            const auto* row = actual.data<const float>() + actual.get_size() - vocab;
            ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(row, oracle.data<float>() + step * vocab, vocab), 1e-5);
            past += static_cast<int32_t>(tokens.size());
        }
    }
}

TEST(GGUFInkling, PagedBiasContractSurvivesSerialization) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/inkling2-loop.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    const auto model = frontend.convert(frontend.load(temporary.path));
    std::stringstream xml, weights;
    ov::pass::Serialize(xml, weights).run_on_model(model);
    const auto bytes = weights.str();
    ov::Tensor constants(ov::element::u8, {bytes.size()});
    std::memcpy(constants.data(), bytes.data(), bytes.size());
    ov::Core core;
    core.add_extension(std::make_shared<ov::OpExtension<ov::op::internal::GatherMatmul>>());
    auto restored = core.read_model(xml.str(), constants);
    ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(restored));
    std::map<int64_t, size_t> windows;
    for (const auto& node : restored->get_ops()) {
        if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
            EXPECT_EQ(pa->get_input_size(), 29);
            const auto window = ov::as_type_ptr<ov::op::v0::Constant>(pa->get_input_node_shared_ptr(10));
            ASSERT_TRUE(window);
            ++windows[window->cast_vector<int64_t>()[0]];
        }
    }
    // Windows are read from the AdaptToGenAI sliding-window mask: 5 sliding slots (window 2) and 5 global slots.
    EXPECT_EQ(windows, (std::map<int64_t, size_t>{{0, 5}, {2, 5}}));
}

TEST(GGUFInkling, PagedBiasFollowsPrecisionConversion) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/inkling2.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    auto model = frontend.convert(frontend.load(temporary.path));
    ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model));
    ov::pass::ConvertPrecision(ov::element::f16, ov::element::f32).run_on_model(model);
    size_t attentions = 0;
    for (const auto& node : model->get_ops()) {
        if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
            ++attentions;
            ASSERT_EQ(pa->get_input_size(), 29);
            EXPECT_EQ(pa->get_input_element_type(28), ov::element::f32);
        }
    }
    EXPECT_EQ(attentions, 4);
}

TEST(GGUFInkling, PagedAttentionRejectsLiveConvolutionState) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/inkling2.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    auto model = frontend.convert(frontend.load(temporary.path));
    std::shared_ptr<ov::Node> state;
    for (const auto& node : model->get_ops()) {
        const auto read = ov::as_type_ptr<ov::op::util::ReadValueBase>(node);
        if (read && read->get_variable_id().find("conv_state") != std::string::npos) {
            state = read;
            break;
        }
    }
    ASSERT_TRUE(state);
    model->add_results({std::make_shared<ov::op::v0::Result>(state)});
    OV_EXPECT_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model),
                    ov::Exception,
                    testing::HasSubstr("cannot retain unconverted state"));
}

TEST(GGUFInkling, PagedAttentionAllowsUnrelatedGatherMask) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/inkling2-loop.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    auto model = frontend.convert(frontend.load(temporary.path));
    size_t replaced = 0;
    for (const auto& node : model->get_ops()) {
        const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node);
        if (!sdpa)
            continue;
        const auto convert = ov::as_type_ptr<ov::op::v0::Convert>(sdpa->get_input_node_shared_ptr(3));
        ASSERT_TRUE(convert);
        const auto old_mask = ov::as_type_ptr<ov::op::v1::Add>(convert->get_input_node_shared_ptr(0));
        ASSERT_TRUE(old_mask);
        const auto zero = ov::op::v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {0.f});
        const auto indices = ov::op::v0::Constant::create(ov::element::i32, {1, 1, 1, 1}, {0});
        const auto gather = std::make_shared<ov::op::v6::GatherElements>(zero, indices, 3);
        const auto subtract = std::make_shared<ov::op::v1::Subtract>(gather, zero);
        const auto mask = std::make_shared<ov::op::v1::Add>(subtract, old_mask->input_value(1));
        sdpa->input(3).replace_source_output(std::make_shared<ov::op::v0::Convert>(mask, ov::element::f16));
        ++replaced;
    }
    ASSERT_EQ(replaced, 10);
    const auto sinks = model->get_sinks();
    for (const auto& sink : sinks) {
        const auto assign = ov::as_type_ptr<ov::op::util::AssignBase>(sink);
        if (assign && assign->get_variable_id() == "cache_positions")
            model->remove_sink(sink);
    }
    ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model));
    size_t attentions = 0;
    for (const auto& node : model->get_ops()) {
        if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
            ++attentions;
            EXPECT_EQ(pa->get_input_size(), 29);
        }
    }
    EXPECT_EQ(attentions, 10);
}

// Routed experts with separate gate and up weights are emitted in the Optimum layout, which the
// MoE fusion recognizes; a fused gate/up projection keeps MUL_MAT_ID. Flint keeps its F16 rescale
// in that layout, so it is not fused.
TEST(GGUFMoE, RoutedExpertsMatchTheMoeFusionPattern) {
    const std::map<std::string, bool> families{{"qwen3moe", true},
                                               {"qwen3vlmoe", true},
                                               {"qwen35moe", true},
                                               {"afmoe", true},
                                               {"olmoe", true},
                                               {"ernie4_5-moe", true},
                                               {"glm4moe", true},
                                               {"minimax-m2", true},
                                               {"flint-rescale", false},
                                               {"qwen35moe-fused", false},
                                               {"gemma4-moe", false}};
    for (const auto& [family, fused] : families) {
        SCOPED_TRACE(family);
        const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        ov::frontend::gguf::FrontEnd frontend;
        auto model = frontend.convert(frontend.load(temporary.path));
        const auto count = [&](const auto& is_target) {
            const auto ops = model->get_ops();
            return std::count_if(ops.begin(), ops.end(), is_target);
        };
        const auto gather_matmuls = count([](const auto& node) {
            return ov::is_type<ov::op::internal::GatherMatmul>(node);
        });
        ASSERT_GT(gather_matmuls, 0);
        ov::pass::MoeOpFusion().run_on_model(model);
        const auto moes = count([](const auto& node) {
            return ov::is_type<ov::op::internal::MOE>(node);
        });
        if (fused) {
            EXPECT_EQ(moes * 3, gather_matmuls);
        } else {
            EXPECT_EQ(moes, 0);
        }
    }
}

TEST(GGUFAFMoE, MissingAndZeroRoutingUseSigmoidDefaults) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/afmoe.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    const auto& weights = std::get<1>(loaded);
    metadata.erase("afmoe.attention.sliding_window_pattern");
    metadata.erase("afmoe.expert_weights_norm");
    for (const bool explicit_zero : {false, true}) {
        SCOPED_TRACE(explicit_zero);
        metadata.erase("afmoe.expert_gating_func");
        if (explicit_zero) {
            ov::Tensor zero(ov::element::u32, {});
            *zero.data<uint32_t>() = 0;
            metadata["afmoe.expert_gating_func"] = zero;
        }
        detail::MetadataStore store{metadata};
        const auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox);
        EXPECT_FLOAT_EQ(parameters.scales.embedding, std::sqrt(32.0f));
        EXPECT_EQ(parameters.experts.routing, ExpertRouting::Sigmoid);
        EXPECT_FALSE(parameters.experts.normalize_weights);
        const DecoderConfig config(parameters, weights);
        EXPECT_TRUE(config.has_qk_norm);
        EXPECT_FALSE(config.qk_norm_after_rope);
        EXPECT_TRUE(config.has_attn_gate);
        EXPECT_TRUE(config.has_attn_post_norm);
        EXPECT_TRUE(config.has_ffn_post_norm);
        EXPECT_EQ(config.rope_skip_period, 4);
        for (int layer = 0; layer < 4; ++layer) {
            EXPECT_EQ(config.layer_is_swa(layer), layer < 3);
            EXPECT_EQ(config.layer_is_moe(layer), layer > 0);
        }
    }
}

TEST(GGUFAFMoE, ExplicitRoutingWindowAndRopeOverrides) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/afmoe.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    ov::Tensor routing(ov::element::u32, {});
    *routing.data<uint32_t>() = 1;
    metadata["afmoe.expert_gating_func"] = routing;
    ov::Tensor period(ov::element::u32, {});
    *period.data<uint32_t>() = 2;
    metadata["afmoe.attention.sliding_window_pattern"] = period;
    ov::Tensor embedding_scale(ov::element::f32, {});
    *embedding_scale.data<float>() = 3.0f;
    metadata["afmoe.embedding_scale"] = embedding_scale;
    detail::MetadataStore store{metadata};
    DecoderOptions options;
    options.rope_skip_period = 2;
    auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox, options);
    EXPECT_FLOAT_EQ(parameters.scales.embedding, 3.0f);
    EXPECT_EQ(parameters.experts.routing, ExpertRouting::Softmax);
    EXPECT_TRUE(parameters.experts.normalize_weights);
    const DecoderConfig config(parameters, std::get<1>(loaded));
    EXPECT_EQ(config.rope_skip_period, 2);
    for (int layer = 0; layer < 4; ++layer)
        EXPECT_EQ(config.layer_is_swa(layer), layer % 2 == 0);
    parameters.attention.sliding_layers = {0, 1, 0, 1};
    const DecoderConfig listed(parameters, std::get<1>(loaded));
    for (int layer = 0; layer < 4; ++layer)
        EXPECT_EQ(listed.layer_is_swa(layer), layer % 2 == 1);
    parameters.attention.sliding_layers.clear();
    parameters.attention.sliding_window = false;
    parameters.attention.window_size = 0;
    const DecoderConfig global(parameters, std::get<1>(loaded));
    for (int layer = 0; layer < 4; ++layer)
        EXPECT_FALSE(global.layer_is_swa(layer));
    options.rope_skip_period = 0;
    const auto with_rope = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox, options);
    EXPECT_EQ(DecoderConfig(with_rope, std::get<1>(loaded)).rope_skip_period, 0);
}

TEST(GGUFFlint, RopePatternSlidingRopeAndLayerOverrides) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/flint.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    const auto& weights = std::get<1>(loaded);
    {
        detail::MetadataStore store{metadata};
        auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox);
        EXPECT_EQ(parameters.attention.rope_layers, (std::vector<int32_t>{0, 1, 1, 0}));
        EXPECT_FLOAT_EQ(parameters.attention.sliding_rope.freq_base, parameters.attention.rope.freq_base);
        const DecoderConfig config(parameters, weights);
        EXPECT_TRUE(config.has_sinks);
        EXPECT_TRUE(config.moe_sigmoid_gating);
        EXPECT_TRUE(config.expert_weights_norm);
        EXPECT_TRUE(config.moe_rescale_down_input);
        for (int layer = 0; layer < 4; ++layer) {
            const bool sliding = layer == 1 || layer == 2;
            EXPECT_EQ(config.layer_is_swa(layer), sliding);
            EXPECT_EQ(config.layer_has_rope(layer), sliding);
            EXPECT_EQ(config.layer_is_moe(layer), layer > 0);
            EXPECT_FLOAT_EQ(config.layer_rope_config(layer).freq_base, 100.0f);
        }
        parameters.layers.resize(4);
        parameters.layers[0].rope_enabled = true;
        parameters.layers[1].rope_enabled = false;
        const DecoderConfig overridden(parameters, weights);
        EXPECT_TRUE(overridden.layer_has_rope(0));
        EXPECT_FALSE(overridden.layer_has_rope(1));
        EXPECT_TRUE(overridden.layer_has_rope(2));
        parameters.layers.clear();
        parameters.attention.rope_skip_period = 2;
        const DecoderConfig periodic(parameters, weights);
        for (int layer = 0; layer < 4; ++layer)
            EXPECT_EQ(periodic.layer_has_rope(layer), layer % 2 == 0);
        parameters.attention.rope_skip_period = 0;
        parameters.attention.rope_layers = {1, 0};
        EXPECT_THROW(DecoderConfig(parameters, weights), ov::Exception);
    }
    ov::Tensor no_rope(ov::element::boolean, {});
    *no_rope.data<bool>() = false;
    metadata["flint.attention.rope_pattern"] = no_rope;
    detail::MetadataStore store{metadata};
    const DecoderConfig config(resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox), weights);
    for (int layer = 0; layer < 4; ++layer)
        EXPECT_FALSE(config.layer_has_rope(layer));
}

TEST(GGUFDSparkAccuracy, ConfidenceAndMarkovHeadsAreIndependent) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/dspark.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    for (const auto& [rank, confidence, with_markov] :
         {std::tuple{0, false, false}, {0, true, false}, {8, false, false}, {8, true, false}, {8, true, true}}) {
        SCOPED_TRACE(::testing::Message() << rank << ", " << confidence << ", " << with_markov);
        auto loaded = get_gguf_data(temporary.path);
        auto& metadata = std::get<0>(loaded);
        auto& weights = std::get<1>(loaded);
        ov::Tensor rank_value(ov::element::u32, {});
        *rank_value.data<uint32_t>() = static_cast<uint32_t>(rank);
        metadata["dspark.dspark.markov_rank"] = rank_value;
        for (const auto& [key, enabled] :
             {std::pair{"confidence_head", confidence}, {"confidence_head_with_markov", with_markov}}) {
            ov::Tensor flag(ov::element::boolean, {});
            *flag.data<char>() = enabled;
            metadata[std::string("dspark.dspark.") + key] = flag;
        }
        if (rank == 0) {
            weights.erase("dspark.markov_head_a.weight");
            weights.erase("dspark.markov_head_b.weight");
        }
        ov::Tensor projection(ov::element::f32, {1, with_markov ? size_t{72} : size_t{64}});
        std::copy_n(weights.at("dspark.confidence_head.weight").data.data<const float>(),
                    projection.get_size(),
                    projection.data<float>());
        weights["dspark.confidence_head.weight"] = projection;
        detail::MetadataStore store{metadata};
        detail::WeightStore tensors{weights};
        const BuildContext context{GgufMetadata(store), "dspark", &tensors};
        const auto graph = make_dspark_builder(context)->build();
        EXPECT_EQ(graph->model_inputs.count("dspark_prev_tokens"), rank > 0 ? 1u : 0u);
        FrontEnd frontend;
        std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(graph);
        const auto model = frontend.convert(frontend.load(decoder));
        std::set<std::string> outputs;
        for (const auto& output : model->outputs())
            outputs.insert(output.get_names().begin(), output.get_names().end());
        EXPECT_EQ(outputs.count("dspark.confidence_score"), confidence ? 1u : 0u);
        EXPECT_EQ(outputs.count("dspark.corrected_logits"), rank > 0 ? 1u : 0u);
        if (!confidence)
            continue;
        ov::Core core;
        auto compiled = core.compile_model(model,
                                           "CPU",
                                           ov::hint::inference_precision(ov::element::f32),
                                           ov::hint::dynamic_quantization_group_size(0),
                                           ov::inference_num_threads(4));
        auto request = compiled.create_infer_request();
        for (const auto& input : compiled.inputs()) {
            const auto name = input.get_any_name();
            auto shape = input.get_partial_shape();
            for (size_t i = 0; i < shape.size(); ++i)
                if (shape[i].is_dynamic())
                    shape[i] = name == "dspark_ctx_feat" ? 2 : 6;
            ov::Tensor value(input.get_element_type(), shape.to_shape());
            std::memset(value.data(), 0, value.get_byte_size());
            if (input.get_element_type() == ov::element::i32)
                for (size_t i = 0; i < value.get_size(); ++i)
                    value.data<int32_t>()[i] = static_cast<int32_t>(i);
            request.set_tensor(name, value);
        }
        request.infer();
        const auto hidden = request.get_tensor("dspark.hidden");
        const auto score = request.get_tensor("dspark.confidence_score");
        ASSERT_EQ(score.get_size(), 4u);
        for (size_t token = 0; token < 4; ++token) {
            double expected = weights.at("dspark.confidence_head.bias").data.data<const float>()[0];
            for (size_t feature = 0; feature < 64; ++feature)
                expected += hidden.data<const float>()[token * 64 + feature] * projection.data<const float>()[feature];
            if (with_markov)
                for (size_t feature = 0; feature < 8; ++feature)
                    expected +=
                        weights.at("dspark.markov_head_a.weight").data.data<const float>()[token * 8 + feature] *
                        projection.data<const float>()[64 + feature];
            EXPECT_NEAR(score.data<const float>()[token], expected, 1e-6);
        }
    }
}

TEST(GGUFDSparkAccuracy, ConfidenceWithMarkovRequiresPositiveRank) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/dspark.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    ov::Tensor rank(ov::element::u32, {});
    *rank.data<uint32_t>() = 0;
    metadata["dspark.dspark.markov_rank"] = rank;
    detail::MetadataStore store{metadata};
    detail::WeightStore tensors{std::get<1>(loaded)};
    const BuildContext context{GgufMetadata(store), "dspark", &tensors};
    OV_EXPECT_THROW(make_dspark_builder(context)->build(),
                    ov::Exception,
                    testing::HasSubstr("confidence_head_with_markov"));
}

TEST(GGUFHadamardMetadata, MissingAndMistypedFieldsNameTheInvalidKey) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/bonsai2-hadamard.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    detail::MetadataStore store{metadata};
    const GgufMetadata view(store);
    const auto parameters = resolve_decoder_parameters(view, RopeMode::Normal);
    const auto config =
        decoder_weight_transform_metadata(view, parameters.hybrid.time_step_rank, parameters.hybrid.group_count);
    GraphEmitter valid(std::get<1>(loaded), "qwen35");
    EXPECT_NO_THROW(valid.configure_hadamard(config));
    for (const std::string key : {"prism.hadamard.version",
                                  "prism.hadamard.block_size",
                                  "prism.hadamard.transform",
                                  "prism.hadamard.axis",
                                  "prism.hadamard.weight_names",
                                  "prism.hadamard.inverse_weight_names",
                                  "prism.hadamard.sign_mode",
                                  "prism.hadamard.sign_widths",
                                  "prism.hadamard.sign_values",
                                  "prism.hadamard.gdn_v_grouped",
                                  "ssm_time_step_rank",
                                  "ssm_group_count"}) {
        SCOPED_TRACE(key);
        for (const bool missing : {false, true}) {
            if (missing && (key == "prism.hadamard.inverse_weight_names" || key == "prism.hadamard.gdn_v_grouped"))
                continue;
            auto invalid = config;
            if (missing)
                invalid.erase(key);
            else
                invalid[key] = std::monostate{};
            GraphEmitter emitter(std::get<1>(loaded), "qwen35");
            OV_EXPECT_THROW(emitter.configure_hadamard(invalid), ov::Exception, testing::HasSubstr(key));
        }
        if (std::holds_alternative<ov::Tensor>(config.at(key))) {
            auto invalid = config;
            invalid[key] = ov::Tensor(ov::element::f32, {1});
            GraphEmitter emitter(std::get<1>(loaded), "qwen35");
            OV_EXPECT_THROW(emitter.configure_hadamard(invalid), ov::Exception, testing::HasSubstr(key));
        }
    }
}

TEST(GGUFDSparkAccuracy, RejectsOversizedDraftBlocksBeforeBuildingTheGraph) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/dspark.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    auto loaded = ov::frontend::gguf::get_gguf_data(temporary.path);
    auto& metadata = std::get<0>(loaded);
    auto& weights = std::get<1>(loaded);
    ov::frontend::gguf::detail::MetadataStore store{metadata};
    ov::frontend::gguf::detail::WeightStore tensors{weights};
    const ov::frontend::gguf::BuildContext context{ov::frontend::gguf::GgufMetadata(store), "dspark", &tensors};
    for (int64_t block : {int64_t{0}, int64_t{4097}, int64_t{UINT32_MAX}, std::numeric_limits<int64_t>::max()}) {
        SCOPED_TRACE(block);
        ov::Tensor value(ov::element::i64, {});
        *value.data<int64_t>() = block;
        metadata["dspark.dspark.block_size"] = value;
        auto builder = ov::frontend::gguf::make_dspark_builder(context);
        try {
            builder->build();
            FAIL() << "Invalid DSpark block size was accepted";
        } catch (const ov::Exception& error) {
            EXPECT_NE(std::string(error.what()).find("block_size"), std::string::npos);
        }
    }
    ov::Tensor value(ov::element::i64, {});
    *value.data<int64_t>() = 4096;
    metadata["dspark.dspark.block_size"] = value;
    const auto graph = ov::frontend::gguf::make_dspark_builder(context)->build();
    EXPECT_EQ(graph->model_inputs.at("inp_tokens")->get_output_partial_shape(0), (ov::PartialShape{1, 1, 1, 4096}));
    EXPECT_EQ(weights.count("dspark.log_snr_features"), 0);
    const auto features = ov::as_type_ptr<ov::frontend::gguf::GGUFConstant>(
        graph->values->at("dspark.log_snr_features").get_node_shared_ptr());
    ASSERT_TRUE(features);
    EXPECT_EQ(features->source().data.get_byte_size(), 4096 * 128 * sizeof(float));
}

TEST(GGUFDSparkAccuracy, LogSnrUsesNormalizedEndpointsAndRequiresValidBounds) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/dspark.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    const std::string low_key = "dspark.dspark.min_log_snr";
    const std::string high_key = "dspark.dspark.max_log_snr";
    for (const auto& [low, high] : {std::pair{-9.f, 9.f}, {-9.f, 6.f}, {1.f, 5.f}}) {
        auto loaded = get_gguf_data(temporary.path);
        auto& metadata = std::get<0>(loaded);
        for (const auto& [key, value] : {std::pair{low_key, low}, {high_key, high}}) {
            ov::Tensor bound(ov::element::f32, {});
            *bound.data<float>() = value;
            metadata[key] = bound;
        }
        detail::MetadataStore store{metadata};
        detail::WeightStore tensors{std::get<1>(loaded)};
        const BuildContext context{GgufMetadata(store), "dspark", &tensors};
        const auto graph = make_dspark_builder(context)->build();
        const auto features =
            ov::as_type_ptr<GGUFConstant>(graph->values->at("dspark.log_snr_features").get_node_shared_ptr());
        ASSERT_TRUE(features);
        for (size_t pos = 0; pos < 4; ++pos) {
            const float log_snr = pos == 0 ? high : low;
            const float time = (log_snr - low) / (high - low) * 1000.f;
            for (size_t i = 0; i < 64; ++i) {
                const float angle = time * std::exp(-std::log(10000.f) * i / 64.f);
                EXPECT_FLOAT_EQ(features->source().data.data<const float>()[pos * 128 + i], std::sin(angle));
                EXPECT_FLOAT_EQ(features->source().data.data<const float>()[pos * 128 + 64 + i], std::cos(angle));
            }
        }
    }
    for (const auto& [key, value, missing] : {std::tuple{low_key, 0.f, true},
                                              {high_key, 0.f, true},
                                              {low_key, std::numeric_limits<float>::quiet_NaN(), false},
                                              {high_key, std::numeric_limits<float>::infinity(), false},
                                              {low_key, 9.f, false},
                                              {low_key, 10.f, false}}) {
        SCOPED_TRACE(key);
        auto loaded = get_gguf_data(temporary.path);
        auto& metadata = std::get<0>(loaded);
        if (missing) {
            metadata.erase(key);
        } else {
            ov::Tensor bound(ov::element::f32, {});
            *bound.data<float>() = value;
            metadata[key] = bound;
        }
        detail::MetadataStore store{metadata};
        detail::WeightStore tensors{std::get<1>(loaded)};
        const BuildContext context{GgufMetadata(store), "dspark", &tensors};
        OV_EXPECT_THROW(make_dspark_builder(context)->build(), ov::Exception, testing::HasSubstr("log-SNR bounds"));
    }
}

TEST(GGUFHadamardTypes, ExplicitF32SignsFollowF16Activations) {
    using ov::element::f16;
    const ov::PartialShape shape{-1, 8};
    ov::Tensor signs(ov::element::f32, {8});
    for (size_t i = 0; i < 8; ++i)
        signs.data<float>()[i] = i % 3 == 0 ? -1.f : 1.f;
    for (const bool inverse : {false, true}) {
        SCOPED_TRACE(inverse);
        const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
            "GGML_OP_MUL_MAT",
            std::vector<ov_gguf_test::TensorDesc>{{"x", f16, shape}},
            std::vector<ov_gguf_test::TensorDesc>{},
            ov_gguf_test::TensorDesc{"y", f16, shape},
            std::map<std::string, ov::Any>{{"hadamard_block", int64_t{4}},
                                           {"hadamard_signs", signs},
                                           {"hadamard_inverse", inverse}});
        const auto x = std::make_shared<ov::op::v0::Parameter>(f16, shape);
        auto tensor_map = std::make_shared<ov::frontend::gguf::TensorMap>();
        (*tensor_map)["x"] = x;
        const ov::frontend::gguf::NodeContext context(decoder, tensor_map);
        const auto y = ov::frontend::gguf::apply_hadamard(context, x);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
        ASSERT_EQ(y.get_element_type(), f16);
        ov::Core core;
        auto compiled = core.compile_model(model,
                                           "CPU",
                                           ov::hint::inference_precision(ov::element::f32),
                                           ov::inference_num_threads(4));
        ASSERT_EQ(compiled.input().get_element_type(), f16);
        ASSERT_EQ(compiled.output().get_element_type(), f16);
        auto request = compiled.create_infer_request();
        for (size_t rows : {1, 3}) {
            ov::Tensor input(f16, {rows, 8});
            for (size_t i = 0; i < input.get_size(); ++i)
                input.data<ov::float16>()[i] = ov::float16(static_cast<float>(i % 7) - 3.f);
            request.set_input_tensor(input);
            request.infer();
            const auto output = request.get_output_tensor();
            ASSERT_EQ(output.get_shape(), input.get_shape());
            for (size_t offset = 0; offset < input.get_size(); offset += 4) {
                for (size_t column = 0; column < 4; ++column) {
                    float expected = 0.f;
                    for (size_t row = 0; row < 4; ++row) {
                        const size_t bits = row & column;
                        const float sylvester = bits == 1 || bits == 2 ? -1.f : 1.f;
                        expected += static_cast<float>(input.data<ov::float16>()[offset + row]) * sylvester *
                                    (inverse ? 1.f : signs.data<float>()[(offset + row) % 8]);
                    }
                    expected *= .5f * (inverse ? signs.data<float>()[(offset + column) % 8] : 1.f);
                    EXPECT_FLOAT_EQ(static_cast<float>(output.data<ov::float16>()[offset + column]), expected);
                }
            }
        }
    }
}

class GGUFHadamardAccuracy : public ::testing::TestWithParam<std::tuple<int64_t, bool>> {};

TEST_P(GGUFHadamardAccuracy, PreservesSylvesterOrderSignsAndDynamicShapes) {
    const auto block = std::get<0>(GetParam());
    const auto inverse = std::get<1>(GetParam());
    const auto width = static_cast<size_t>(2 * block);
    const ov::PartialShape shape{2, -1, 2 * block};
    ov::Tensor signs(ov::element::f32, {width});
    for (size_t i = 0; i < width; ++i)
        signs.data<float>()[i] = i % 3 == 0 ? -1.f : 1.f;
    const std::vector<int64_t> heads = block == 8 && !inverse ? std::vector<int64_t>{2, 2, 4} : std::vector<int64_t>{};
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_MUL_MAT",
        std::vector<ov_gguf_test::TensorDesc>{{"x", ov::element::f32, shape}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"y", ov::element::f32, shape},
        std::map<std::string, ov::Any>{{"hadamard_block", block},
                                       {"hadamard_signs", signs},
                                       {"hadamard_inverse", inverse},
                                       {"hadamard_gdn_heads", heads}});
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto tensor_map = std::make_shared<ov::frontend::gguf::TensorMap>();
    (*tensor_map)["x"] = x;
    const ov::frontend::gguf::NodeContext context(decoder, tensor_map);
    const auto y = ov::frontend::gguf::apply_hadamard(context, x);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
    size_t constant_bytes = 0;
    size_t stages = 0;
    size_t matrices = 0;
    for (const auto& op : model->get_ordered_ops()) {
        matrices += op->get_type_name() == std::string("MatMul");
        EXPECT_NE(op->get_type_name(), std::string("Split"));
        EXPECT_NE(op->get_type_name(), std::string("Concat"));
        if (op->get_type_name() == std::string("Gather")) {
            ++stages;
            EXPECT_EQ(op->get_output_partial_shape(0).rank(), 2);
        }
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op))
            constant_bytes += constant->get_byte_size();
    }
    const bool matrix_form = inverse && block >= 256;
    EXPECT_EQ(matrices, matrix_form ? 1 : 0);
    EXPECT_EQ(stages, matrix_form ? 0 : static_cast<size_t>(std::log2(block)));
    EXPECT_LE(constant_bytes, signs.get_byte_size() + stages * block * 12 + matrices * block * block * 4 + 128);
    ov::Core core;
    auto compiled =
        core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32), ov::inference_num_threads(4));
    auto request = compiled.create_infer_request();
    const auto sylvester_sign = [](size_t row, size_t column) {
        size_t bits = row & column;
        bool odd = false;
        while (bits) {
            odd = !odd;
            bits &= bits - 1;
        }
        return odd ? -1. : 1.;
    };
    for (size_t rows : {1, 3, 1}) {
        SCOPED_TRACE(rows);
        ov::Tensor input(ov::element::f32, {2, rows, width});
        for (size_t i = 0; i < input.get_size(); ++i)
            input.data<float>()[i] = block < 4096 ? std::sin(static_cast<float>(i) * .37f) : 0.f;
        if (block == 4096)
            for (size_t group = 0; group < input.get_size() / block; ++group)
                input.data<float>()[group * block + (group * 17 + 3) % block] = static_cast<float>(group + 1);
        std::vector<float> ordered(input.data<float>(), input.data<float>() + input.get_size());
        if (!heads.empty())
            for (size_t row = 0; row < 2 * rows; ++row)
                for (size_t a = 0; a < 2; ++a)
                    for (size_t b = 0; b < 2; ++b)
                        for (size_t d = 0; d < 4; ++d)
                            ordered[row * width + (b * 2 + a) * 4 + d] =
                                input.data<float>()[row * width + (a * 2 + b) * 4 + d];
        std::vector<float> expected(input.get_size());
        for (size_t group = 0; group < input.get_size() / block; ++group) {
            for (size_t column = 0; column < static_cast<size_t>(block); ++column) {
                double sum = 0.;
                const auto accumulate = [&](size_t row) {
                    const auto index = group * block + row;
                    const auto sign = inverse ? 1.f : signs.data<float>()[index % width];
                    sum += ordered[index] * sign * sylvester_sign(row, column);
                };
                if (block == 4096)
                    accumulate((group * 17 + 3) % block);
                else
                    for (size_t row = 0; row < static_cast<size_t>(block); ++row)
                        accumulate(row);
                expected[group * block + column] =
                    static_cast<float>(sum / std::sqrt(static_cast<double>(block))) *
                    (inverse ? signs.data<float>()[(group * block + column) % width] : 1.f);
            }
        }
        request.set_input_tensor(input);
        request.infer();
        EXPECT_EQ(request.get_output_tensor().get_shape(), input.get_shape());
        ov_gguf_test::expect_near(request.get_output_tensor(), expected, 2e-5f);
    }
}

INSTANTIATE_TEST_SUITE_P(
    BlockSizes,
    GGUFHadamardAccuracy,
    ::testing::Combine(::testing::Values(int64_t{1}, int64_t{2}, int64_t{8}, int64_t{64}, int64_t{1024}, int64_t{4096}),
                       ::testing::Bool()));

TEST(GGUFHadamardTypes, MatrixCacheIsScopedToConversionAndPrecision) {
    using namespace ov::frontend::gguf;
    const ov::PartialShape shape{1, -1, 2048};
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_MUL_MAT",
        std::vector<ov_gguf_test::TensorDesc>{{"x", ov::element::f32, shape}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"y", ov::element::f32, shape},
        std::map<std::string, ov::Any>{{"hadamard_block", int64_t{1024}}});
    auto tensor_map = std::make_shared<TensorMap>();
    const auto cache = std::make_shared<ConstantCache>();
    const NodeContext first(decoder, tensor_map, cache);
    const NodeContext second(decoder, tensor_map, cache);
    const NodeContext separate(decoder, tensor_map, std::make_shared<ConstantCache>());
    const auto f32 = first.get_hadamard_matrix(ov::element::f32);
    EXPECT_EQ(f32, second.get_hadamard_matrix(ov::element::f32));
    EXPECT_NE(f32, separate.get_hadamard_matrix(ov::element::f32));
    const auto f16 = second.get_hadamard_matrix(ov::element::f16);
    EXPECT_NE(f32, f16);
    EXPECT_EQ(f32->get_shape(), (ov::Shape{1024, 1024}));
    EXPECT_EQ(f16->get_element_type(), ov::element::f16);
    EXPECT_EQ(f32->cast_vector<float>(), f16->cast_vector<float>());
    const auto smaller_matrix = first.get_hadamard_matrix(ov::element::f32, 512);
    EXPECT_NE(f32, smaller_matrix);
    EXPECT_EQ(smaller_matrix, second.get_hadamard_matrix(ov::element::f32, 512));
    EXPECT_EQ(smaller_matrix->get_shape(), (ov::Shape{512, 512}));
    for (const auto type : {ov::element::f32, ov::element::f16}) {
        const auto x = std::make_shared<ov::op::v0::Parameter>(type, shape);
        const auto y = apply_hadamard(first, x, true);
        const auto matmul = y.get_node_shared_ptr()->get_input_node_shared_ptr(0);
        ASSERT_EQ(matmul->get_type_name(), std::string("MatMul"));
        EXPECT_EQ(matmul->get_input_node_shared_ptr(1), first.get_hadamard_matrix(type));
        EXPECT_EQ(y.get_partial_shape(), shape);
        EXPECT_EQ(y.get_element_type(), type);
    }
}

TEST(GGUFHadamardTypes, ConstantsAreSharedWithinEachConversion) {
    using namespace ov::frontend::gguf;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/bonsai2-hadamard.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    FrontEnd frontend;
    auto input_model = frontend.load(temporary.path);
    const auto first = frontend.convert(input_model);
    const auto second = frontend.convert(input_model);
    for (const auto& model : {first, second}) {
        for (const auto& node : model->get_ops()) {
            if (const auto gdn = ov::as_type_ptr<ov::op::internal::GatedDeltaNet>(node)) {
                EXPECT_EQ(gdn->get_input_partial_shape(0)[2], 2);
                EXPECT_EQ(gdn->get_input_partial_shape(1)[2], 2);
                EXPECT_EQ(gdn->get_input_partial_shape(2)[2], 4);
            }
        }
    }
    const auto rotation_constants = [](const std::shared_ptr<ov::Model>& model) {
        std::set<ov::Node*> constants;
        size_t stages = 0;
        for (const auto& node : model->get_ops()) {
            if (node->get_type_name() != std::string("Gather") || node->get_input_partial_shape(0).rank() != 2)
                continue;
            const auto indices = ov::as_type_ptr<ov::op::v0::Constant>(node->get_input_node_shared_ptr(1));
            if (!indices || indices->get_shape() != ov::Shape{8})
                continue;
            const auto values = indices->cast_vector<int64_t>();
            const auto stride = values[0];
            bool butterfly = stride > 0 && stride < 8 && (stride & (stride - 1)) == 0;
            for (int64_t i = 0; i < 8; ++i)
                butterfly &= values[i] == (i ^ stride);
            if (butterfly) {
                ++stages;
                constants.insert(indices.get());
            }
        }
        EXPECT_GT(stages, 3);
        EXPECT_EQ(constants.size(), 3);
        return constants;
    };
    const auto first_constants = rotation_constants(first);
    const auto second_constants = rotation_constants(second);
    for (auto* constant : first_constants)
        EXPECT_EQ(second_constants.count(constant), 0);
}

TEST(GGUFDSparkAccuracy, NoncausalDraftBlocksMatchPrismCPU) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/dspark.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    auto model = frontend.convert(frontend.load(temporary.path));
    EXPECT_FALSE(ov::frontend::gguf::pass::AdaptToGenAI().run_on_model(model));
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       "CPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::hint::dynamic_quantization_group_size(0),
                                       ov::inference_num_threads(4));
    auto request = compiled.create_infer_request();
    for (size_t rows : {2, 3, 2}) {
        SCOPED_TRACE(rows);
        const auto count = rows + 4;
        for (const auto& input : compiled.inputs()) {
            const auto name = input.get_any_name();
            auto shape = input.get_partial_shape();
            for (size_t i = 0; i < shape.size(); ++i)
                if (shape[i].is_dynamic())
                    shape[i] = name == "dspark_ctx_feat" ? rows : count;
            ov::Tensor value(input.get_element_type(), shape.to_shape());
            std::memset(value.data(), 0, value.get_byte_size());
            if (name == "dspark_ctx_feat") {
                for (size_t i = 0; i < value.get_size(); ++i)
                    value.data<float>()[i] = std::sin(static_cast<float>(i)) * .1f;
            } else if (name == "inp_tokens" || name == "dspark_prev_tokens" || name == "inp_pos" ||
                       name == "inp_kv_idx") {
                for (size_t i = 0; i < value.get_size(); ++i)
                    value.data<int32_t>()[i] =
                        static_cast<int32_t>(i) + (name == "inp_tokens" || name == "dspark_prev_tokens" ? 1 : 0);
            }
            request.set_tensor(name, value);
        }
        request.infer();
        const auto actual = request.get_tensor("logits");
        const auto& expected = ov_gguf_test::npz_array(arrays, "logits_" + std::to_string(rows));
        ASSERT_EQ(actual.get_size(), expected.num_vals);
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(actual.data<const float>(), expected.data<float>(), actual.get_size()),
            1e-5);
        const auto hidden = request.get_tensor("dspark.hidden");
        const auto corrected = request.get_tensor("dspark.corrected_logits");
        const auto confidence = request.get_tensor("dspark.confidence_score");
        const auto* a = ov_gguf_test::npz_array(arrays, "dspark.markov_head_a.weight").data<float>();
        const auto* b = ov_gguf_test::npz_array(arrays, "dspark.markov_head_b.weight").data<float>();
        const auto* c = ov_gguf_test::npz_array(arrays, "dspark.confidence_head.weight").data<float>();
        const auto bias = ov_gguf_test::npz_array(arrays, "dspark.confidence_head.bias").data<float>()[0];
        for (size_t token = 0; token < 4; ++token) {
            double score = bias;
            for (size_t feature = 0; feature < 64; ++feature)
                score += hidden.data<const float>()[token * 64 + feature] * c[feature];
            for (size_t rank = 0; rank < 8; ++rank)
                score += a[(token + 1) * 8 + rank] * c[64 + rank];
            EXPECT_NEAR(confidence.data<const float>()[token], score, 1e-6);
            for (size_t vocab = 0; vocab < 256; ++vocab) {
                double logit = actual.data<const float>()[token * 256 + vocab];
                for (size_t rank = 0; rank < 8; ++rank)
                    logit += a[(token + 1) * 8 + rank] * b[vocab * 8 + rank];
                EXPECT_NEAR(corrected.data<const float>()[token * 256 + vocab], logit, 1e-6);
            }
        }
    }
}

// Check batching and beam reordering against independent stateful requests. The
// same synthetic checkpoints are qualified against llama.cpp below.
void check_batched_decode(const std::shared_ptr<ov::Model>& model,
                          const std::shared_ptr<ov::Model>& embedding_model = nullptr) {
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       "CPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::num_streams(1),
                                       ov::inference_num_threads(4),
                                       ov::hint::dynamic_quantization_group_size(0),
                                       ov::hint::kv_cache_precision(ov::element::f16));
    auto first = compiled.create_infer_request();
    auto second = compiled.create_infer_request();
    auto batch = compiled.create_infer_request();
    ov::InferRequest lookup;
    if (embedding_model)
        lookup = core.compile_model(embedding_model, "CPU", ov::hint::inference_precision(ov::element::f32))
                     .create_infer_request();
    const auto infer = [&lookup](ov::InferRequest& request,
                                 size_t batch_size,
                                 const std::vector<int64_t>& ids,
                                 const std::vector<int64_t>& mask,
                                 const std::vector<int64_t>& positions,
                                 const std::vector<int32_t>& beams) {
        set_tensor(request, "input_ids", ov::element::i64, {batch_size, ids.size() / batch_size}, ids);
        if (lookup) {
            lookup.set_tensor("input_ids", request.get_tensor("input_ids"));
            lookup.infer();
            request.set_tensor("inputs_embeds", lookup.get_tensor("inputs_embeds"));
        }
        set_tensor(request, "attention_mask", ov::element::i64, {batch_size, mask.size() / batch_size}, mask);
        set_tensor(request, "position_ids", ov::element::i64, {batch_size, positions.size() / batch_size}, positions);
        set_tensor(request, "beam_idx", ov::element::i32, {batch_size}, beams);
        request.infer();
        return ov_gguf_test::last_position_logits(request.get_tensor("logits"));
    };
    const auto compare =
        [](const std::vector<float>& actual, const std::vector<float>& first, const std::vector<float>& second) {
            auto expected = first;
            expected.insert(expected.end(), second.begin(), second.end());
            ASSERT_EQ(actual.size(), expected.size());
            ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(actual.data(), expected.data(), actual.size()), 1e-5);
        };
    auto a = infer(first, 1, {1, 2, 3}, {1, 1, 1}, {0, 1, 2}, {0});
    auto b = infer(second, 1, {2, 3}, {1, 1}, {0, 1}, {0});
    compare(infer(batch, 2, {1, 2, 3, 0, 2, 3}, {1, 1, 1, 0, 1, 1}, {0, 1, 2, 0, 0, 1}, {0, 0}), a, b);
    a = infer(first, 1, {4}, {1, 1, 1, 1}, {3}, {0});
    b = infer(second, 1, {5}, {1, 1, 1}, {2}, {0});
    compare(infer(batch, 2, {5, 4}, {0, 1, 1, 1, 1, 1, 1, 1}, {2, 3}, {1, 0}), b, a);
    for (auto* request : {&first, &second, &batch})
        for (auto state : request->query_state())
            state.reset();
    auto fresh = compiled.create_infer_request();
    a = infer(fresh, 1, {6, 2}, {1, 1}, {0, 1}, {0});
    compare(infer(batch, 2, {6, 2, 6, 2}, {1, 1, 1, 1}, {0, 1, 0, 1}, {0, 0}), a, a);
    compare(infer(first, 1, {6, 2}, {1, 1}, {0, 1}, {0}), a, {});
    compare(infer(second, 1, {6, 2}, {1, 1}, {0, 1}, {0}), a, {});
}

TEST(GGUFMultimodalBackboneAdaptation, Lfm2SupportsBatchesAndBeamReordering) {
    for (const auto* family : {"lfm2", "lfm2-attention-first", "lfm2moe"}) {
        SCOPED_TRACE(family);
        auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        ov::frontend::gguf::FrontEnd frontend;
        frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
        auto model = frontend.convert(frontend.load(temporary.path));
        check_batched_decode(model);
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
        ASSERT_NO_THROW(manager.run_passes(model));
        model->reshape({{"input_ids", {5}}, {"position_ids", {5}}});
        size_t attention = 0, convolution = 0;
        for (const auto& node : model->get_ops()) {
            attention += ov::is_type<ov::op::PagedAttentionExtension>(node);
            convolution += ov::is_type<ov::op::internal::PagedCausalConv1D>(node);
        }
        EXPECT_EQ(attention, 2);
        EXPECT_EQ(convolution, 2);
        EXPECT_TRUE(model->get_sinks().empty());
    }
}

TEST(GGUFMultimodalBackboneAdaptation, Qwen4ExpSupportsLeftPaddingAndBeamReordering) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen4exp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    auto model = frontend.convert(frontend.load(temporary.path));
    EXPECT_EQ(model->input("input_ids").get_partial_shape(), (ov::PartialShape{-1, -1}));
    EXPECT_EQ(model->input("beam_idx").get_partial_shape(), (ov::PartialShape{-1}));
    if (const auto type = ov_gguf_test::unsupported_sparse_attention_op(model); !type.empty())
        GTEST_SKIP() << "The CPU plugin does not support " << type;
    // Pad id 0 differs from the n-gram EOS (31), so the padded row must not hash the padding.
    check_batched_decode(model);

    using Mode = ov::frontend::gguf::GenAIExtension::InputMode;
    ov::frontend::gguf::FrontEnd text_frontend;
    auto extension = std::make_shared<ov::frontend::gguf::GenAIExtension>(Mode::EMBEDS_TO_LOGITS_TEXT);
    text_frontend.add_extension(extension);
    auto text_model = text_frontend.convert(text_frontend.load(temporary.path));
    ASSERT_NO_THROW(text_model->input("input_ids"));
    check_batched_decode(text_model, extension->get_embedding_model());
}

TEST(GGUFMultimodalBackboneAdaptation, Qwen4ExpEmbedsModelConvertsToPagedAttention) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen4exp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>(
        ov::frontend::gguf::GenAIExtension::InputMode::EMBEDS_TO_LOGITS));
    auto model = frontend.convert(frontend.load(temporary.path));
    ov::Core core;
    const auto supported = core.query_model(model, "CPU");
    bool cpu_sparse = true;
    size_t sparse = 0;
    for (const auto& node : model->get_ops()) {
        if (!ov::is_type<ov::op::v17::SparseAttention>(node))
            continue;
        ++sparse;
        cpu_sparse &= supported.count(node->get_friendly_name()) > 0;
    }
    ASSERT_GT(sparse, 0);
    ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model));
    size_t paged = 0;
    for (const auto& node : model->get_ops()) {
        if (std::string(node->get_type_name()) != "PagedSparseAttention")
            continue;
        ++paged;
        // Query, key and value are packed to [tokens, heads * head_size] with a static width.
        for (size_t input = 0; input < 3; ++input) {
            const auto& shape = node->get_input_partial_shape(input);
            ASSERT_EQ(shape.rank().get_length(), 2);
            EXPECT_TRUE(shape[1].is_static()) << input << " " << shape;
        }
    }
    EXPECT_EQ(paged, sparse);
    if (!cpu_sparse)
        GTEST_SKIP() << "The CPU plugin does not support SparseAttention";
    EXPECT_NO_THROW(core.compile_model(model, "CPU"));
}

namespace {

ov::Tensor i64_tensor(const ov::Shape& shape, const std::vector<int64_t>& values) {
    ov::Tensor tensor(ov::element::i64, shape);
    std::copy(values.begin(), values.end(), tensor.data<int64_t>());
    return tensor;
}

struct NgramStep {
    std::vector<int64_t> positions;
    ov::Tensor ids, mask, beam, ngram_embeddings;
};

// Runs prefill and two decode steps through `reference` (token inputs) and, via `feed`, the request
// under test, which takes the n-gram rows from `ngram_lookup`. Returns the final n-gram history.
ov::Tensor expect_ngram_steps_match(ov::InferRequest& reference,
                                    ov::InferRequest& ngram_lookup,
                                    ov::InferRequest& tested,
                                    const std::function<void(const NgramStep&)>& feed) {
    // EOS starts the history of a new sequence.
    ov::Tensor history = i64_tensor({1, 2}, {31, 31});
    size_t past = 0;
    for (const std::vector<int64_t>& tokens : {std::vector<int64_t>{1, 2, 3}, {4}, {5, 6}}) {
        const auto count = tokens.size();
        NgramStep step;
        step.positions.resize(count);
        std::iota(step.positions.begin(), step.positions.end(), static_cast<int64_t>(past));
        step.ids = i64_tensor({1, count}, tokens);
        step.mask = i64_tensor({1, past + count}, std::vector<int64_t>(past + count, 1));
        step.beam = ov::Tensor(ov::element::i32, {1});
        step.beam.data<int32_t>()[0] = 0;
        reference.set_tensor("input_ids", step.ids);
        reference.set_tensor("attention_mask", step.mask);
        reference.set_tensor("position_ids", i64_tensor({1, count}, step.positions));
        reference.set_tensor("beam_idx", step.beam);
        reference.infer();

        ngram_lookup.set_tensor("input_ids", step.ids);
        ngram_lookup.set_tensor("ngram_history", history);
        ngram_lookup.infer();
        const auto next_history = ngram_lookup.get_tensor("new_ngram_history");
        history = ov::Tensor(next_history.get_element_type(), next_history.get_shape());
        next_history.copy_to(history);
        step.ngram_embeddings = ngram_lookup.get_tensor("ngram_embeddings");
        feed(step);
        tested.infer();

        const auto expected = reference.get_tensor("logits"), actual = tested.get_tensor("logits");
        EXPECT_EQ(actual.get_shape(), expected.get_shape());
        if (actual.get_shape() != expected.get_shape())
            break;
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(actual.data<const float>(), expected.data<const float>(), actual.get_size()),
            1e-6,
            "past=" + std::to_string(past));
        past += count;
    }
    return history;
}

}  // namespace

TEST(GGUFMultimodalBackboneAdaptation, Qwen4ExpNgramLookupModelMatchesTokenInputs) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen4exp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    using Mode = ov::frontend::gguf::GenAIExtension::InputMode;
    const auto convert = [&](Mode mode) {
        ov::frontend::gguf::FrontEnd frontend;
        auto extension = std::make_shared<ov::frontend::gguf::GenAIExtension>(mode);
        frontend.add_extension(extension);
        auto model = frontend.convert(frontend.load(temporary.path));
        return std::make_pair(model, extension);
    };
    auto [ids_model, unused] = convert(Mode::IDS_TO_LOGITS);
    auto [embeds_model, extension] = convert(Mode::EMBEDS_TO_LOGITS);
    const auto ngram = extension->get_ngram_embedding_model();
    ASSERT_TRUE(ngram);
    EXPECT_EQ(ngram->input("ngram_history").get_partial_shape(), (ov::PartialShape{-1, 2}));
    EXPECT_EQ(ngram->output("ngram_embeddings").get_partial_shape(), (ov::PartialShape{-1, -1, 1, 16}));
    EXPECT_EQ(embeds_model->input("ngram_embeddings").get_partial_shape(), (ov::PartialShape{-1, -1, 1, 16}));
    for (const auto& variable : embeds_model->get_variables())
        EXPECT_NE(variable->get_info().variable_id, "ngram_history");
    ov::Core core;
    if (const auto type = ov_gguf_test::unsupported_sparse_attention_op(ids_model); !type.empty())
        GTEST_SKIP() << "The CPU plugin does not support " << type;
    const auto compile = [&](const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    };
    auto ids_request = compile(ids_model), embeds_request = compile(embeds_model);
    auto lookup = compile(extension->get_embedding_model()), ngram_lookup = compile(ngram);
    const auto history =
        expect_ngram_steps_match(ids_request, ngram_lookup, embeds_request, [&](const NgramStep& step) {
            lookup.set_tensor("input_ids", step.ids);
            lookup.infer();
            std::vector<int64_t> sections;
            for (size_t s = 0; s < 4; ++s)
                sections.insert(sections.end(), step.positions.begin(), step.positions.end());
            embeds_request.set_tensor("inputs_embeds", lookup.get_tensor("inputs_embeds"));
            embeds_request.set_tensor("ngram_embeddings", step.ngram_embeddings);
            embeds_request.set_tensor("attention_mask", step.mask);
            embeds_request.set_tensor("position_ids", i64_tensor({4, 1, step.positions.size()}, sections));
            embeds_request.set_tensor("beam_idx", step.beam);
        });
    EXPECT_EQ(history.data<int64_t>()[0], 5);
    EXPECT_EQ(history.data<int64_t>()[1], 6);
}

TEST(GGUFMultimodalBackboneAdaptation, Qwen4ExpSplitNgramLookupMatchesTokenInputs) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen4exp.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    const auto convert = [&](bool split) {
        ov::frontend::gguf::FrontEnd frontend;
        ov::frontend::gguf::GenAIAdaptOptions options;
        options.split_ngram_embeddings = split;
        return ov::frontend::gguf::adapt_to_genai(frontend.convert(frontend.load(temporary.path)), options);
    };
    const auto whole = convert(false);
    const auto split = convert(true);
    EXPECT_FALSE(whole.count("text_embeddings_ngram"));
    EXPECT_FALSE(split.count("text_embeddings"));
    ASSERT_TRUE(split.count("text_embeddings_ngram"));
    const auto& language = split.at("language");
    EXPECT_EQ(language->input("ngram_embeddings").get_partial_shape(), (ov::PartialShape{-1, -1, 1, 16}));
    EXPECT_EQ(language->input("position_ids").get_partial_shape().rank(), 2);
    EXPECT_NO_THROW(language->input("input_ids"));
    EXPECT_EQ(split.at("text_embeddings_ngram")->get_rt_info<int64_t>("ngram_padding_token_id"), 31);
    for (const auto& variable : language->get_variables())
        EXPECT_NE(variable->get_info().variable_id, "ngram_history");

    ov::Core core;
    if (const auto type = ov_gguf_test::unsupported_sparse_attention_op(whole.at("language")); !type.empty())
        GTEST_SKIP() << "The CPU plugin does not support " << type;
    const auto compile = [&](const std::shared_ptr<ov::Model>& model) {
        return core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    };
    auto whole_request = compile(whole.at("language")), split_request = compile(language);
    auto ngram_lookup = compile(split.at("text_embeddings_ngram"));
    expect_ngram_steps_match(whole_request, ngram_lookup, split_request, [&](const NgramStep& step) {
        split_request.set_tensor("input_ids", step.ids);
        split_request.set_tensor("attention_mask", step.mask);
        split_request.set_tensor("position_ids", i64_tensor({1, step.positions.size()}, step.positions));
        split_request.set_tensor("beam_idx", step.beam);
        split_request.set_tensor("ngram_embeddings", step.ngram_embeddings);
    });
}

static size_t count_rank3_gates(const std::shared_ptr<ov::Model>& model, const std::string& prefix) {
    size_t gates = 0;
    for (const auto& node : model->get_ops()) {
        const auto& name = node->get_friendly_name();
        for (const auto* gate : {"attn_gate", "attn_gate_sig", "kqv_gated"}) {
            if (ov::util::ends_with(name, prefix + gate)) {
                ++gates;
                EXPECT_EQ(node->get_output_partial_shape(0).rank(), 3) << name;
            }
        }
    }
    return gates;
}

TEST(GGUFMultimodalBackboneAdaptation, TernaryAttentionGatesRestoreRankBeforeSigmoid) {
    using namespace ov::frontend::gguf;
    for (const auto type : {ov::element::f32, ov::element::u2}) {
        const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/muse-glimmer.npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        auto loaded = get_gguf_data(temporary.path);
        auto& weights = std::get<1>(loaded);
        const auto name = "blk.0.attn_gate.weight";
        auto& gate = weights.at(name);
        if (type == ov::element::f32) {
            gate = GgufWeight(ov::Tensor(type, gate.shape));
            gate.source_name = name;
        } else {
            size_t elements = 1;
            for (const auto dim : gate.shape)
                elements *= dim;
            ASSERT_EQ(elements % 64, 0);
            gate.data = ov::Tensor(ov::element::u8, {elements / 64 * 18});
            std::memset(gate.data.data(), 0, gate.data.get_byte_size());
            gate.qtype = GGUF_TYPE_Q2_0;
            gate.source_name = name;
            gate.native = true;
            gate.mapped.reset();
        }
        const auto& metadata = std::get<0>(loaded);
        detail::MetadataStore store{metadata};
        const auto parameters = resolve_decoder_parameters(GgufMetadata(store), RopeMode::Neox);
        detail::WeightStore tensors{weights};
        const BuildContext context{GgufMetadata(store), parameters.architecture, &tensors};
        DecoderBuilder builder(context, parameters);
        const auto graph = builder.build();
        const auto node = std::find_if(graph->nodes.begin(), graph->nodes.end(), [](const auto& op) {
            return op.name == "blk.0.attn_gate";
        });
        ASSERT_NE(node, graph->nodes.end());
        EXPECT_EQ(node->attributes.at("activation_rank").as<int>(), type == ov::element::u2 ? 4 : 3);
        for (const auto* name : {"blk.0.kqv_gate_input", "blk.0.kqv_gated_4d"}) {
            const auto reshapes = std::count_if(graph->nodes.begin(), graph->nodes.end(), [&](const auto& op) {
                return op.name == name;
            });
            EXPECT_EQ(reshapes, type == ov::element::u2 ? 0 : 1);
        }
    }
}

TEST(GGUFMultimodalBackboneAdaptation, AttentionGatesPreserveBatchAndBeamShapes) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/muse-glimmer.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
    const auto model = frontend.convert(frontend.load(temporary.path));
    EXPECT_GT(count_rank3_gates(model, "."), 0);
    check_batched_decode(model);
}

TEST(GGUFMultimodalBackboneAdaptation, Rank3HeadRemainsVisibleToGenAI) {
    using namespace ov::frontend::gguf;
    for (const auto* family : {"llama", "bonsai2-hadamard", "gemma4-mqa"}) {
        SCOPED_TRACE(family);
        const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        FrontEnd frontend;
        frontend.add_extension(
            std::make_shared<ov::frontend::DecoderTransformationExtension>(pass::GGUFMakeStateful()));
        const auto model = frontend.convert(frontend.load(temporary.path));
        std::shared_ptr<ov::op::v0::MatMul> head;
        for (const auto& node : model->get_ops()) {
            if (ov::util::ends_with(node->get_friendly_name(), "result_output"))
                head = ov::as_type_ptr<ov::op::v0::MatMul>(node);
        }
        ASSERT_NE(head, nullptr);
        const auto targets = head->output(0).get_target_inputs();
        const auto width = head->get_input_partial_shape(0)[3].get_length();
        head->input(0).replace_source_output(std::make_shared<ov::op::v1::Reshape>(
            head->input_value(0),
            ov::op::v0::Constant::create(ov::element::i64, {3}, std::vector<int64_t>{0, -1, width}),
            true));
        head->revalidate_and_infer_types();
        const auto restored =
            std::make_shared<ov::op::v0::Unsqueeze>(head, ov::op::v0::Constant::create(ov::element::i64, {1}, {1}));
        for (auto target : targets)
            target.replace_source_output(restored);
        model->validate_nodes_and_infer_types();
        ASSERT_TRUE(pass::AdaptToGenAI().run_on_model(model));
        auto output = model->get_results()[0]->input_value(0);
        for (size_t depth = 0; output.get_node_shared_ptr() != head && depth < 4; ++depth) {
            const auto type = std::string(output.get_node()->get_type_name());
            ASSERT_TRUE(type == "Multiply" || type == "Divide" || type == "Tanh") << type;
            output = output.get_node()->input_value(0);
        }
        EXPECT_EQ(output.get_node_shared_ptr(), head);
        EXPECT_EQ(head->get_input_partial_shape(0).rank(), 3);
        ASSERT_NO_THROW(ov::pass::SDPAToPagedAttention().run_on_model(model));
        ASSERT_NO_THROW(model->reshape({{"input_ids", {5}}, {"position_ids", {5}}}));
        EXPECT_EQ(model->output().get_partial_shape()[0], 5);
    }
}

TEST(GGUFMultimodalBackboneAdaptation, Lfm3SupportsBatchesAndBeamReordering) {
    for (const auto* family : {"lfm3", "lfm3-attention-first", "lfm3-wide-query"}) {
        SCOPED_TRACE(family);
        const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        ov::frontend::gguf::FrontEnd frontend;
        frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
        auto model = frontend.convert(frontend.load(temporary.path));
        EXPECT_EQ(model->output("audio_hidden_states").get_partial_shape().rank().get_length(), 3);
        check_batched_decode(model);
    }
}

TEST(GGUFMultimodalBackboneAdaptation, QwenAndGemmaSupportBatchesAndPagedAttention) {
    for (const auto* family : {"qwen35",
                               "qwen3next",
                               "qwen3next-legacy",
                               "bonsai2-hadamard",
                               "qwen35moe",
                               "qwen35moe-fused",
                               "gemma4-mqa",
                               "gemma4-moe",
                               "gemma4-ple"}) {
        SCOPED_TRACE(family);
        auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        if (std::string(family) == "gemma4-ple") {
            const auto loaded = ov::frontend::gguf::get_gguf_data(temporary.path);
            const auto& weights = std::get<1>(loaded);
            EXPECT_EQ(weights.count("blk.0.attn_k.weight"), 1);
            EXPECT_EQ(weights.count("blk.0.attn_v.weight"), 1);
            EXPECT_EQ(weights.count("blk.1.attn_k.weight"), 1);
            for (const auto* name :
                 {"blk.2.attn_k.weight", "blk.2.attn_v.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"}) {
                EXPECT_EQ(weights.count(name), 0) << name;
            }
        }
        ov::frontend::gguf::FrontEnd frontend;
        register_deferred_decoder(frontend, family);
        frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
        auto model = frontend.convert(frontend.load(temporary.path));
        if (std::string(family).find("qwen35") == 0 || std::string(family) == "bonsai2-hadamard") {
            EXPECT_GT(count_rank3_gates(model, "."), 0);
            EXPECT_EQ(count_rank3_gates(model, "_blk.3."), 3);
        }
        check_batched_decode(model);
        ov::pass::Manager manager;
        manager.register_pass<ov::pass::SDPAToPagedAttention>();
        ASSERT_NO_THROW(manager.run_passes(model));
        // Multiple tokens expose accidental [tokens,tokens,...] M-RoPE broadcasts.
        model->reshape({{"input_ids", {5}}, {"position_ids", {5}}});
        const bool gemma = std::string(family).find("gemma4") == 0;
        size_t attention = 0, recurrent = 0;
        for (const auto& node : model->get_ops()) {
            if (auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
                ++attention;
                const auto& query_shape = pa->get_input_partial_shape(0);
                EXPECT_EQ(query_shape.rank(), 2);
                EXPECT_EQ(query_shape[0], 5);
                EXPECT_TRUE(query_shape[1] == 64 || (gemma && query_shape[1] == 32));
            }
            if (auto gdn = ov::as_type_ptr<ov::op::internal::PagedGatedDeltaNet>(node)) {
                ++recurrent;
                EXPECT_EQ(gdn->get_input_partial_shape(0)[0], 5);
            }
        }
        EXPECT_EQ(attention, gemma ? (std::string(family) == "gemma4-ple" ? 4 : 2) : 1);
        EXPECT_EQ(recurrent, gemma ? 0 : 3);
        EXPECT_TRUE(model->get_sinks().empty());
    }
}

TEST(GGUFMultimodalBackboneAdaptation, AdaptToGenAIReturnsDecoderModels) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/gemma4-ple.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    const auto input = frontend.load(temporary.path);
    using Mode = ov::frontend::gguf::pass::AdaptToGenAI::InputMode;
    for (const auto mode : {Mode::IDS_TO_LOGITS, Mode::EMBEDS_TO_LOGITS}) {
        const bool embeds = mode == Mode::EMBEDS_TO_LOGITS;
        SCOPED_TRACE(embeds);
        const auto converted = frontend.convert(input);
        const auto models = ov::frontend::gguf::adapt_to_genai(converted, {mode});
        std::set<std::string> names;
        for (const auto& [name, model] : models)
            names.insert(name);
        const std::set<std::string> expected =
            embeds ? std::set<std::string>{"language", "text_embeddings", "text_embeddings_per_layer"}
                   : std::set<std::string>{"language"};
        EXPECT_EQ(names, expected);
        const auto& language = models.at("language");
        EXPECT_EQ(language, converted);
        EXPECT_FALSE(language->get_variables().empty());
        EXPECT_NO_THROW(language->input("beam_idx"));
        EXPECT_NO_THROW(language->input(embeds ? "inputs_embeds" : "input_ids"));
        OV_EXPECT_THROW(ov::frontend::gguf::adapt_to_genai(language, {mode}),
                        ov::Exception,
                        testing::HasSubstr("already adapted"));
    }
}

// Gemma3/Gemma4 scale token lookups only, as in llama.cpp, so the scale belongs to the embedding
// model and injected media embeddings reach the decoder unscaled.
TEST(GGUFMultimodalBackboneAdaptation, EmbeddingModelPreservesTokenScaling) {
    for (const auto* family : {"gemma3", "gemma4-mqa", "gemma4-ple", "lfm2", "lfm2moe", "inkling2"}) {
        SCOPED_TRACE(family);
        auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        const auto convert = [&] {
            ov::frontend::gguf::FrontEnd frontend;
            frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(
                ov::frontend::gguf::pass::GGUFMakeStateful()));
            return frontend.convert(frontend.load(temporary.path));
        };
        auto token_model = convert();
        ov::frontend::gguf::pass::AdaptToGenAI().run_on_model(token_model);
        ov::frontend::gguf::FrontEnd frontend;
        auto extension = std::make_shared<ov::frontend::gguf::GenAIExtension>(
            ov::frontend::gguf::GenAIExtension::InputMode::EMBEDS_TO_LOGITS);
        frontend.add_extension(extension);
        const auto input = frontend.load(temporary.path);
        auto embedded_model = frontend.convert(input);
        ASSERT_TRUE(extension->get_embedding_model());
        EXPECT_EQ(bool(extension->get_per_layer_embedding_model()), std::string(family) == "gemma4-ple");
        embedded_model = frontend.convert(input);
        const auto embedding_model = extension->get_embedding_model();
        const auto width = embedding_model->output("inputs_embeds").get_partial_shape()[2].get_length();
        const auto embedding_ops = embedding_model->get_ops();
        const bool scaled =
            std::any_of(embedding_ops.begin(), embedding_ops.end(), [&](const std::shared_ptr<ov::Node>& node) {
                if (!ov::is_type<ov::op::v1::Multiply>(node))
                    return false;
                auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node->get_input_node_shared_ptr(1));
                return constant && ov::shape_size(constant->get_shape()) == 1 &&
                       std::abs(constant->cast_vector<float>()[0] - std::sqrt(float(width))) < 1e-4f;
            });
        EXPECT_EQ(scaled, std::string(family).find("lfm2") != 0 && std::string(family) != "inkling2");

        ov::Core core;
        const auto compile = [&](const std::shared_ptr<ov::Model>& model) {
            return core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32))
                .create_infer_request();
        };
        auto tokens = compile(token_model), values = compile(embedded_model), lookup = compile(embedding_model);
        ov::Tensor ids(ov::element::i64, {1, 3}), mask(ov::element::i64, {1, 3}), positions(ov::element::i64, {1, 3});
        for (int64_t i = 0; i < 3; ++i) {
            ids.data<int64_t>()[i] = i + 1;
            positions.data<int64_t>()[i] = i;
        }
        std::fill_n(mask.data<int64_t>(), 3, 1);
        ov::Tensor beam(ov::element::i32, {1});
        beam.data<int32_t>()[0] = 0;
        lookup.set_tensor("input_ids", ids);
        lookup.infer();
        if (std::string(family) == "inkling2") {
            const auto loaded = ov::frontend::gguf::get_gguf_data(temporary.path);
            const auto& weights = std::get<1>(loaded);
            const auto* table = weights.at("token_embd.weight").data.data<const float>();
            const auto* norm = weights.at("token_embd_norm.weight").data.data<const float>();
            const auto embeddings = lookup.get_tensor("inputs_embeds");
            for (int token = 0; token < 3; ++token) {
                double mean_square = 0;
                for (int feature = 0; feature < width; ++feature)
                    mean_square += std::pow(table[(token + 1) * width + feature], 2) / width;
                for (int feature = 0; feature < width; ++feature)
                    EXPECT_NEAR(embeddings.data<const float>()[token * width + feature],
                                table[(token + 1) * width + feature] * norm[feature] / std::sqrt(mean_square + 1e-6),
                                1e-5);
            }
        }
        for (auto* request : {&tokens, &values}) {
            request->set_tensor("attention_mask", mask);
            request->set_tensor("position_ids", positions);
            request->set_tensor("beam_idx", beam);
        }
        tokens.set_tensor("input_ids", ids);
        values.set_tensor("inputs_embeds", lookup.get_tensor("inputs_embeds"));
        for (const auto& input : embedded_model->inputs()) {
            if (input.get_names().count("token_type_ids")) {
                ov::Tensor types(ov::element::i64, {1, 3});
                std::fill_n(types.data<int64_t>(), 3, 0);
                values.set_tensor("token_type_ids", types);
            }
            if (input.get_names().count("per_layer_inputs")) {
                auto per_layer = compile(extension->get_per_layer_embedding_model());
                per_layer.set_tensor("input_ids", ids);
                per_layer.infer();
                values.set_tensor("per_layer_inputs", per_layer.get_tensor("per_layer_inputs"));
            }
        }
        tokens.infer();
        values.infer();
        const auto expected = tokens.get_output_tensor(), actual = values.get_output_tensor();
        ASSERT_EQ(actual.get_shape(), expected.get_shape());
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(actual.data<const float>(), expected.data<const float>(), actual.get_size()),
            1e-10);
    }
}

// Adapters registered as transformation extensions run during conversion and must already see
// the architecture and projector metadata they select their changes by.
TEST(GGUFMultimodalBackboneAdaptation, AdaptersRegisteredAsExtensionsSeeModelMetadata) {
    using ov::frontend::DecoderTransformationExtension;
    namespace pass = ov::frontend::gguf::pass;
    const auto convert = [](const std::string& fixture, const std::vector<std::shared_ptr<ov::Extension>>& passes) {
        auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/" + fixture);
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        ov::frontend::gguf::FrontEnd frontend;
        for (const auto& extension : passes)
            frontend.add_extension(extension);
        return frontend.convert(frontend.load(temporary.path));
    };
    const auto names = [](const auto& ports) {
        std::set<std::string> result;
        for (const auto& port : ports)
            result.insert(port.get_any_name());
        return result;
    };
    const auto language = convert("arch_accuracy/gemma3.npz",
                                  {std::make_shared<DecoderTransformationExtension>(pass::GGUFMakeStateful()),
                                   std::make_shared<DecoderTransformationExtension>(
                                       pass::AdaptToGenAI(pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS))});
    EXPECT_EQ(names(language->inputs()).count("token_type_ids"), 1);
    const auto vision = convert("mmproj_accuracy/qwen3vl_merger.npz",
                                {std::make_shared<DecoderTransformationExtension>(
                                    pass::AdaptMmprojToGenAI(pass::AdaptMmprojToGenAI::Modality::VISION))});
    EXPECT_EQ(names(vision->outputs()), (std::set<std::string>{"image_features", "deepstack_features.0"}));
}

// The Gated-DeltaNet key-head count divides the value-head count; a missing or zero one must
// fail conversion with a message instead of dividing by zero.
TEST(GGUFMultimodalBackboneAdaptation, GatedDeltaNetRejectsMissingOrZeroGroupCount) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen35.npz");
    const auto& model = ov_gguf_test::npz_array(arrays, "model");
    const std::string key = "qwen35.ssm.group_count";
    for (const bool missing : {false, true}) {
        SCOPED_TRACE(missing ? "missing" : "zero");
        std::vector<uint8_t> bytes(model.data<uint8_t>(), model.data<uint8_t>() + model.num_vals);
        const auto at = std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
        ASSERT_NE(at, bytes.end());
        if (missing) {
            at[key.size() - 1] = 'X';  // the loader then defaults the count to zero
        } else {
            const auto value = at + key.size() + sizeof(uint32_t);  // after the u32 type tag
            std::fill(value, value + sizeof(uint32_t), 0);
        }
        cnpy::NpyArray patched({bytes.size()}, sizeof(uint8_t), false);
        std::copy(bytes.begin(), bytes.end(), patched.data<uint8_t>());
        const ov_gguf_test::TemporaryGguf temporary(patched);
        ov::frontend::gguf::FrontEnd frontend;
        OV_EXPECT_THROW(frontend.convert(frontend.load(temporary.path)),
                        ov::Exception,
                        testing::HasSubstr("ssm.group_count"));
    }
}

// The grouped-query KV broadcast may reach MakeStateful as Multiply(ones, Unsqueeze(kv)); the
// cache read behind it must still be found, so the fused cache gets its batch-shaped initializer.
TEST(GGUFMultimodalBackboneAdaptation, MakeStatefulFindsCachesBehindReversedGroupedQueryMultiply) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen3.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    for (const bool reversed : {false, true}) {
        SCOPED_TRACE(reversed ? "ones * kv" : "kv * ones");
        size_t rewritten = 0;
        const auto to_multiply = [&](const std::shared_ptr<ov::Model>& model) {
            for (const auto& node : model->get_ordered_ops()) {
                auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(node);
                auto shape = broadcast ? ov::as_type_ptr<ov::op::v0::Constant>(broadcast->get_input_node_shared_ptr(1))
                                       : nullptr;
                if (!shape || !ov::is_type<ov::op::v0::Unsqueeze>(broadcast->get_input_node_ptr(0)))
                    continue;
                auto ones = ov::op::v0::Constant::create(broadcast->get_output_element_type(0),
                                                         ov::Shape(shape->cast_vector<size_t>()),
                                                         {1.f});
                const auto kv = broadcast->input_value(0);
                ov::replace_node(broadcast,
                                 reversed ? std::make_shared<ov::op::v1::Multiply>(ones, kv)
                                          : std::make_shared<ov::op::v1::Multiply>(kv, ones));
                broadcast->input(0).replace_source_output(ones);  // the replaced node no longer reads kv
                ++rewritten;
            }
            return rewritten > 0;
        };
        ov::frontend::gguf::FrontEnd frontend;
        frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(to_multiply));
        frontend.add_extension(std::make_shared<ov::frontend::DecoderTransformationExtension>(
            ov::frontend::gguf::pass::GGUFMakeStateful()));
        std::shared_ptr<ov::Model> model;
        ASSERT_NO_THROW(model = frontend.convert(frontend.load(temporary.path)));
        ASSERT_GT(rewritten, 0u);
        size_t batch_initialized = 0;
        for (const auto& node : model->get_ordered_ops()) {
            if (ov::is_type<ov::op::v6::ReadValue>(node) && node->get_input_size() == 1 &&
                ov::is_type<ov::op::v3::Broadcast>(node->get_input_node_ptr(0)))
                ++batch_initialized;
        }
        EXPECT_EQ(batch_initialized, rewritten);
    }
}

TEST(GGUFMultimodalBackboneAdaptation, Lfm2RejectsMissingOrInvalidConvolutionCache) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/lfm2.npz");
    const auto& model = ov_gguf_test::npz_array(arrays, "model");
    const std::string key = "lfm2.shortconv.l_cache";
    for (const int cache : {-1, 0, 1}) {
        SCOPED_TRACE(cache);
        std::vector<uint8_t> bytes(model.data<uint8_t>(), model.data<uint8_t>() + model.num_vals);
        const auto at = std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
        ASSERT_NE(at, bytes.end());
        if (cache < 0) {
            at[key.size() - 1] = 'X';
        } else {
            const auto value = at + key.size() + sizeof(uint32_t);
            std::fill(value, value + sizeof(uint32_t), 0);
            *value = static_cast<uint8_t>(cache);
        }
        cnpy::NpyArray patched({bytes.size()}, sizeof(uint8_t), false);
        std::copy(bytes.begin(), bytes.end(), patched.data<uint8_t>());
        const ov_gguf_test::TemporaryGguf temporary(patched);
        ov::frontend::gguf::FrontEnd frontend;
        OV_EXPECT_THROW(frontend.convert(frontend.load(temporary.path)),
                        ov::Exception,
                        testing::HasSubstr("shortconv.l_cache"));
    }
}

TEST(GGUFMultimodalBackboneAdaptation, Lfm3RejectsMissingRequiredMetadataAndWeights) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/lfm3.npz");
    const auto& model = ov_gguf_test::npz_array(arrays, "model");
    for (const auto& [key, diagnostic] : std::vector<std::pair<std::string, std::string>>{
             {"lfm3.shortconv.l_cache", "shortconv.l_cache"},
             {"lfm3.attention.sliding_window_pattern", "sliding-window metadata"},
             {"lfm3.rope.freq_base_swa", "sliding-window metadata"},
             {"blk.0.post_ffw_norm.weight", "both post norms"},
             {"blk.1.attn_gate.weight", "attn_gate.weight"},
             {"output_norm.weight", "output_norm.weight"},
             {"rope_freqs.weight", "rope_freqs.weight"}}) {
        SCOPED_TRACE(key);
        std::vector<uint8_t> bytes(model.data<uint8_t>(), model.data<uint8_t>() + model.num_vals);
        const auto at = std::search(bytes.begin(), bytes.end(), key.begin(), key.end());
        ASSERT_NE(at, bytes.end());
        at[key.size() - 1] = 'X';
        cnpy::NpyArray patched({bytes.size()}, sizeof(uint8_t), false);
        std::copy(bytes.begin(), bytes.end(), patched.data<uint8_t>());
        const ov_gguf_test::TemporaryGguf temporary(patched);
        ov::frontend::gguf::FrontEnd frontend;
        OV_EXPECT_THROW(frontend.convert(frontend.load(temporary.path)), ov::Exception, testing::HasSubstr(diagnostic));
    }
}

namespace {
struct GgufKeyValue {
    std::string key;
    uint32_t type;
    std::vector<uint8_t> value;
};

// Rewrites GGUF metadata while preserving tensor infos and tensor data.
std::vector<uint8_t> rewrite_gguf_metadata(const std::vector<uint8_t>& bytes,
                                           const std::function<void(std::vector<GgufKeyValue>&)>& edit) {
    size_t pos = 0;
    const auto read = [&](auto& value) {
        OPENVINO_ASSERT(pos + sizeof(value) <= bytes.size(), "truncated GGUF");
        std::memcpy(&value, bytes.data() + pos, sizeof(value));
        pos += sizeof(value);
    };
    const auto read_string = [&] {
        uint64_t size = 0;
        read(size);
        OPENVINO_ASSERT(pos + size <= bytes.size(), "truncated GGUF");
        std::string value(bytes.begin() + pos, bytes.begin() + pos + size);
        pos += size;
        return value;
    };
    const auto scalar_size = [](uint32_t type) -> size_t {
        static const std::map<uint32_t, size_t>
            sizes{{0, 1}, {1, 1}, {2, 2}, {3, 2}, {4, 4}, {5, 4}, {6, 4}, {7, 1}, {10, 8}, {11, 8}, {12, 8}};
        const auto it = sizes.find(type);
        OPENVINO_ASSERT(it != sizes.end(), "unexpected GGUF value type ", type);
        return it->second;
    };
    const auto skip_value = [&](uint32_t type) {
        if (type == 8) {
            read_string();
        } else if (type == 9) {
            uint32_t element_type = 0;
            uint64_t count = 0;
            read(element_type);
            read(count);
            for (uint64_t i = 0; i < count; ++i) {
                if (element_type == 8) {
                    read_string();
                } else {
                    pos += scalar_size(element_type);
                }
            }
        } else {
            pos += scalar_size(type);
        }
        OPENVINO_ASSERT(pos <= bytes.size(), "truncated GGUF");
    };

    uint32_t magic = 0, version = 0;
    uint64_t tensors = 0, kv_count = 0;
    read(magic);
    read(version);
    read(tensors);
    read(kv_count);
    std::vector<GgufKeyValue> kvs;
    uint64_t alignment = 32;
    for (uint64_t i = 0; i < kv_count; ++i) {
        GgufKeyValue kv;
        kv.key = read_string();
        read(kv.type);
        const auto begin = pos;
        skip_value(kv.type);
        kv.value.assign(bytes.begin() + begin, bytes.begin() + pos);
        if (kv.key == "general.alignment") {
            uint32_t value = 0;
            std::memcpy(&value, kv.value.data(), sizeof(value));
            alignment = value;
        }
        kvs.push_back(std::move(kv));
    }
    const auto infos_begin = pos;
    for (uint64_t i = 0; i < tensors; ++i) {
        read_string();
        uint32_t dims = 0;
        read(dims);
        pos += dims * sizeof(uint64_t) + sizeof(uint32_t) + sizeof(uint64_t);
    }
    const auto infos_end = pos;
    const auto data_begin = (infos_end + alignment - 1) / alignment * alignment;
    OPENVINO_ASSERT(data_begin <= bytes.size(), "truncated GGUF");

    edit(kvs);

    std::vector<uint8_t> out;
    const auto write = [&](const auto& value) {
        const auto* raw = reinterpret_cast<const uint8_t*>(&value);
        out.insert(out.end(), raw, raw + sizeof(value));
    };
    write(magic);
    write(version);
    write(tensors);
    write(static_cast<uint64_t>(kvs.size()));
    for (const auto& kv : kvs) {
        write(static_cast<uint64_t>(kv.key.size()));
        out.insert(out.end(), kv.key.begin(), kv.key.end());
        write(kv.type);
        out.insert(out.end(), kv.value.begin(), kv.value.end());
    }
    out.insert(out.end(), bytes.begin() + infos_begin, bytes.begin() + infos_end);
    out.resize((out.size() + alignment - 1) / alignment * alignment, 0);
    out.insert(out.end(), bytes.begin() + data_begin, bytes.end());
    return out;
}

GgufKeyValue gguf_u32(const std::string& key, uint32_t value) {
    const auto* raw = reinterpret_cast<const uint8_t*>(&value);
    return {key, 4, std::vector<uint8_t>(raw, raw + sizeof(value))};
}

GgufKeyValue gguf_string(const std::string& key, const std::string& value) {
    GgufKeyValue kv{key, 8, {}};
    const uint64_t size = value.size();
    const auto* raw = reinterpret_cast<const uint8_t*>(&size);
    kv.value.assign(raw, raw + sizeof(size));
    kv.value.insert(kv.value.end(), value.begin(), value.end());
    return kv;
}

void set_gguf_value(std::vector<GgufKeyValue>& kvs, const GgufKeyValue& value) {
    const auto it = std::find_if(kvs.begin(), kvs.end(), [&](const GgufKeyValue& kv) {
        return kv.key == value.key;
    });
    if (it == kvs.end()) {
        kvs.push_back(value);
    } else {
        *it = value;
    }
}
}  // namespace

TEST(GGUFEmbeddingAccuracy, NoncausalLfm2RejectsUnsupportedConfigurations) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/lfm2-encoder.npz");
    const auto& model = ov_gguf_test::npz_array(arrays, "model");
    const std::vector<uint8_t> original(model.data<uint8_t>(), model.data<uint8_t>() + model.num_vals);
    using Edit = std::function<void(std::vector<GgufKeyValue>&)>;
    for (const auto& [name, edit, diagnostic] : std::vector<std::tuple<std::string, Edit, std::string>>{
             {"lfm2moe",
              [](std::vector<GgufKeyValue>& kvs) {
                  for (auto& kv : kvs) {
                      if (kv.key.rfind("lfm2.", 0) == 0) {
                          kv.key = "lfm2moe." + kv.key.substr(5);
                      }
                  }
                  set_gguf_value(kvs, gguf_string("general.architecture", "lfm2moe"));
              },
              "noncausal attention is supported only for lfm2, not lfm2moe"},
             {"sliding_window",
              [](std::vector<GgufKeyValue>& kvs) {
                  set_gguf_value(kvs, gguf_u32("lfm2.attention.sliding_window", 4));
              },
              "does not support sliding-window attention"},
             {"decision_heads",
              [](std::vector<GgufKeyValue>& kvs) {
                  set_gguf_value(kvs, gguf_u32("lfm2.decision.block_count", 1));
              },
              "decision heads are not supported"},
             {"even_kernel",
              [](std::vector<GgufKeyValue>& kvs) {
                  set_gguf_value(kvs, gguf_u32("lfm2.shortconv.l_cache", 4));
              },
              "centered short convolution requires an odd kernel"},
             {"kernel_mismatch",
              [](std::vector<GgufKeyValue>& kvs) {
                  set_gguf_value(kvs, gguf_u32("lfm2.shortconv.l_cache", 5));
              },
              "weight width does not match shortconv.l_cache"}}) {
        SCOPED_TRACE(name);
        const auto bytes = rewrite_gguf_metadata(original, edit);
        cnpy::NpyArray patched({bytes.size()}, sizeof(uint8_t), false);
        std::copy(bytes.begin(), bytes.end(), patched.data<uint8_t>());
        const ov_gguf_test::TemporaryGguf temporary(patched);
        ov::frontend::gguf::FrontEnd frontend;
        OV_EXPECT_THROW(frontend.convert(frontend.load(temporary.path)), ov::Exception, testing::HasSubstr(diagnostic));
    }
}

TEST(GGUFEmbeddingAccuracy, TokenEmbeddingsAndPoolingMatchLlamaCPU) {
    for (const auto* family : {"llama-embed",
                               "llama-embed-noncausal",
                               "llama-embed-mean",
                               "llama-embed-cls",
                               "llama-embed-last",
                               "lfm2-encoder",
                               "lfm2-embed-mean",
                               "lfm2-embed-cls",
                               "lfm2-embed-last",
                               "lfm2-colbert"}) {
        SCOPED_TRACE(family);
        auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + family + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        ov::frontend::gguf::FrontEnd frontend;
        auto model = frontend.convert(frontend.load(temporary.path));
        ASSERT_EQ(model->get_results().size(), 1);
        EXPECT_NO_THROW(model->output("embeddings"));
        for (const auto mode : {ov::frontend::gguf::pass::AdaptToGenAI::InputMode::IDS_TO_LOGITS,
                                ov::frontend::gguf::pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS}) {
            ov::frontend::gguf::pass::AdaptToGenAI adapter(mode);
            EXPECT_FALSE(adapter.run_on_model(model));
        }
        ov::Core core;
        auto compiled = core.compile_model(model,
                                           "CPU",
                                           ov::hint::inference_precision(ov::element::f32),
                                           ov::hint::dynamic_quantization_group_size(0));
        auto request = compiled.create_infer_request();
        EXPECT_TRUE(request.query_state().empty());
        const auto infer = [&](size_t count, bool compare_reference) {
            for (const auto& input : compiled.inputs()) {
                const auto name = input.get_any_name();
                if (name == "token_len_per_seq") {
                    ov::Tensor lengths(ov::element::i64, {1});
                    lengths.data<int64_t>()[0] = count;
                    request.set_tensor(name, lengths);
                } else if (name == "self_kq_mask") {
                    ov::Tensor mask(ov::element::f32, {1, 1, count, count});
                    for (size_t q = 0; q < count; ++q)
                        for (size_t k = 0; k < count; ++k)
                            mask.data<float>()[q * count + k] = k <= q ? 0.f : -INFINITY;
                    request.set_tensor(name, mask);
                } else {
                    ASSERT_TRUE(name == "inp_tokens" || name == "inp_pos");
                    ov::Tensor values(ov::element::i32, {1, 1, 1, count});
                    for (size_t i = 0; i < count; ++i)
                        values.data<int32_t>()[i] = static_cast<int32_t>(i) + (name == "inp_tokens" ? 1 : 0);
                    request.set_tensor(name, values);
                }
            }
            request.infer();
            auto output = request.get_tensor("embeddings");
            const auto& expected = ov_gguf_test::npz_array(arrays, "embeddings");
            const bool pooled = expected.shape.front() == 1;
            ASSERT_EQ(output.get_shape(), (ov::Shape{pooled ? 1 : count, expected.shape.back()}));
            if (compare_reference || std::string(family) == "llama-embed") {
                ov_gguf_test::expect_nmse_below(
                    ov_gguf_test::nmse(output.data<const float>(), expected.data<float>(), output.get_size()),
                    1e-5);
            }
        };
        infer(3, true);
        infer(1, false);
        infer(2, false);
        infer(3, true);
    }
}

TEST(GGUFArchitectureAccuracy, Lfm3D1WholePromptMatchesLlamaCPU) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/lfm3-d1.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    auto model = frontend.convert(frontend.load(temporary.path));
    for (const auto mode : {ov::frontend::gguf::pass::AdaptToGenAI::InputMode::IDS_TO_LOGITS,
                            ov::frontend::gguf::pass::AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS}) {
        ov::frontend::gguf::pass::AdaptToGenAI adapter(mode);
        EXPECT_FALSE(adapter.run_on_model(model));
    }
    const auto& expected = ov_gguf_test::npz_array(arrays, "logits");
    ASSERT_EQ(expected.shape.size(), 2);
    const size_t count = expected.shape[0];
    const size_t vocab = expected.shape[1];
    ASSERT_EQ(count, 6);
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       "CPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::hint::dynamic_quantization_group_size(0));
    auto request = compiled.create_infer_request();
    EXPECT_TRUE(request.query_state().empty());
    for (const auto& input : compiled.inputs()) {
        const auto name = input.get_any_name();
        if (name == "self_kq_mask_swa") {
            // The fixture's window is 2: sliding layers stay causal, full-attention layers are bidirectional.
            ov::Tensor mask(ov::element::f32, {1, 1, count, count});
            for (size_t q = 0; q < count; ++q)
                for (size_t k = 0; k < count; ++k)
                    mask.data<float>()[q * count + k] = k <= q && q - k < 2 ? 0.f : -INFINITY;
            request.set_tensor(name, mask);
        } else {
            ASSERT_TRUE(name == "inp_tokens" || name == "inp_pos" || name == "inp_out_ids") << name;
            ov::Tensor values(ov::element::i32, {1, 1, 1, count});
            for (size_t i = 0; i < count; ++i)
                values.data<int32_t>()[i] = static_cast<int32_t>(i) + (name == "inp_tokens" ? 1 : 0);
            request.set_tensor(name, values);
        }
    }
    request.infer();
    auto output = request.get_output_tensor(0);
    ASSERT_EQ(output.get_size(), count * vocab);
    ov_gguf_test::expect_nmse_below(
        ov_gguf_test::nmse(output.data<const float>(), expected.data<float>(), output.get_size()),
        1e-5);
}

TEST(GGUFArchitectureAccuracy, Qwen35ClassifierRejectsUnsupportedHeads) {
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/qwen35-cls.npz");
    const auto& model = ov_gguf_test::npz_array(arrays, "model");
    const std::vector<uint8_t> original(model.data<uint8_t>(), model.data<uint8_t>() + model.num_vals);
    using Edit = std::function<void(std::vector<GgufKeyValue>&)>;
    const auto drop = [](const std::string& key) {
        return [key](std::vector<GgufKeyValue>& kvs) {
            kvs.erase(std::remove_if(kvs.begin(),
                                     kvs.end(),
                                     [&key](const GgufKeyValue& kv) {
                                         return kv.key == key;
                                     }),
                      kvs.end());
        };
    };
    for (const auto& [name, edit, diagnostic] : std::vector<std::tuple<std::string, Edit, std::string>>{
             {"pooling_none",
              [](std::vector<GgufKeyValue>& kvs) {
                  set_gguf_value(kvs, gguf_u32("qwen35.pooling_type", 0));
              },
              "requires LAST pooling"},
             {"no_labels", drop("qwen35.classifier.output_labels"), "requires LAST pooling"},
             {"output_width",
              [](std::vector<GgufKeyValue>& kvs) {
                  set_gguf_value(kvs, gguf_u32("qwen35.embedding_length_out", 3));
              },
              "does not match"}}) {
        SCOPED_TRACE(name);
        const auto bytes = rewrite_gguf_metadata(original, edit);
        cnpy::NpyArray patched({bytes.size()}, sizeof(uint8_t), false);
        std::copy(bytes.begin(), bytes.end(), patched.data<uint8_t>());
        const ov_gguf_test::TemporaryGguf temporary(patched);
        ov::frontend::gguf::FrontEnd frontend;
        OV_EXPECT_THROW(frontend.convert(frontend.load(temporary.path)), ov::Exception, testing::HasSubstr(diagnostic));
    }
}

TEST(GGUFArchitectureAccuracy, Qwen35ClassifierScoresEveryTokenLikeLlamaCPU) {
    using namespace ov::frontend::gguf;
    for (const std::string fixture : {"qwen35-cls", "qwen35-cls-bias"}) {
        SCOPED_TRACE(fixture);
        auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + fixture + ".npz");
        const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
        const auto& expected = ov_gguf_test::npz_array(arrays, "scores");
        ASSERT_EQ(expected.shape.size(), 2);
        const size_t count = expected.shape[0];
        const size_t labels = expected.shape[1];
        ASSERT_EQ(count, 6);
        ASSERT_EQ(labels, 2);
        for (const auto mode :
             {GenAIExtension::InputMode::IDS_TO_LOGITS, GenAIExtension::InputMode::EMBEDS_TO_LOGITS}) {
            const bool embeds = mode == GenAIExtension::InputMode::EMBEDS_TO_LOGITS;
            SCOPED_TRACE(embeds ? "inputs_embeds" : "input_ids");
            FrontEnd frontend;
            auto genai = std::make_shared<GenAIExtension>(mode);
            frontend.add_extension(genai);
            auto model = frontend.convert(frontend.load(temporary.path));
            const auto info = model->get_rt_info<ov::AnyMap>("gguf_classifier");
            EXPECT_EQ(info.at("num_labels").as<std::string>(), "2");
            const auto id2label = info.at("id2label").as<ov::AnyMap>();
            EXPECT_EQ(id2label.at("0").as<std::string>(), "inconsistent");
            EXPECT_EQ(id2label.at("1").as<std::string>(), "consistent");
            // A sequence-classification consumer pools the last attended row itself.
            const auto& logits_shape = model->output("logits").get_partial_shape();
            ASSERT_EQ(logits_shape.rank().get_length(), 3);
            EXPECT_EQ(logits_shape[2], static_cast<int64_t>(labels));

            ov::Core core;
            const auto properties = ov::AnyMap{ov::hint::inference_precision(ov::element::f32),
                                               ov::hint::dynamic_quantization_group_size(0),
                                               ov::hint::kv_cache_precision(ov::element::f16)};
            const auto positions_rank = model->input("position_ids").get_partial_shape().rank().get_length();
            auto request = core.compile_model(model, "CPU", properties).create_infer_request();
            // The sequence-classification consumer pools the last attended row behind the "logits" Result.
            ov::preprocess::PrePostProcessor processor(model);
            processor.output("logits").postprocess().custom([&model](const ov::Output<ov::Node>& logits) {
                using namespace ov::op;
                auto axis = v0::Constant::create(ov::element::i64, {1}, {1});
                auto last = std::make_shared<v1::Subtract>(
                    std::make_shared<v1::ReduceSum>(model->input("attention_mask"), axis),
                    v0::Constant::create(ov::element::i64, {1}, {1}));
                return std::make_shared<v8::Gather>(logits, last, axis, 1);
            });
            auto pooled = core.compile_model(processor.build(), "CPU", properties).create_infer_request();
            EXPECT_FALSE(request.query_state().empty());
            const auto ids_tensor = [count](const ov::element::Type& type) {
                ov::Tensor ids(type, {1, count});
                for (size_t i = 0; i < count; ++i) {
                    if (type == ov::element::i64)
                        ids.data<int64_t>()[i] = static_cast<int64_t>(i + 1);
                    else
                        ids.data<int32_t>()[i] = static_cast<int32_t>(i + 1);
                }
                return ids;
            };
            if (embeds) {
                ASSERT_NE(genai->get_embedding_model(), nullptr);
                auto lookup =
                    core.compile_model(genai->get_embedding_model(), "CPU", properties).create_infer_request();
                lookup.set_input_tensor(ids_tensor(lookup.get_compiled_model().input().get_element_type()));
                lookup.infer();
                for (auto* target : {&request, &pooled})
                    target->set_tensor("inputs_embeds", lookup.get_output_tensor());
            } else {
                for (auto* target : {&request, &pooled})
                    target->set_tensor("input_ids", ids_tensor(ov::element::i64));
            }
            ov::Tensor mask(ov::element::i64, {1, count});
            std::fill_n(mask.data<int64_t>(), count, int64_t{1});
            const size_t sections = positions_rank == 3 ? 4 : 1;
            ov::Tensor positions(ov::element::i64,
                                 positions_rank == 3 ? ov::Shape{sections, 1, count} : ov::Shape{1, count});
            // GenAI's first M-RoPE section is llama.cpp's fourth, 0 for text tokens.
            for (size_t section = 0; section < sections; ++section)
                for (size_t i = 0; i < count; ++i)
                    positions.data<int64_t>()[section * count + i] =
                        sections == 4 && section == 0 ? 0 : static_cast<int64_t>(i);
            ov::Tensor beams(ov::element::i32, {1});
            beams.data<int32_t>()[0] = 0;
            for (auto* target : {&request, &pooled}) {
                target->set_tensor("attention_mask", mask);
                target->set_tensor("position_ids", positions);
                target->set_tensor("beam_idx", beams);
                target->infer();
            }
            const auto output = request.get_tensor("logits");
            ASSERT_EQ(output.get_shape(), (ov::Shape{1, count, labels}));
            ov_gguf_test::expect_nmse_below(
                ov_gguf_test::nmse(output.data<const float>(), expected.data<float>(), output.get_size()),
                1e-5);
            const auto last = pooled.get_tensor("logits");
            ASSERT_EQ(last.get_shape(), (ov::Shape{1, labels}));
            ov_gguf_test::expect_nmse_below(
                ov_gguf_test::nmse(last.data<const float>(), expected.data<float>() + (count - 1) * labels, labels),
                1e-5);
        }
    }
}

TEST(GGUFEmbeddingAccuracy, RealCheckpointTokenEmbeddingsMatchLlamaCPU) {
    const auto* directory = std::getenv("OV_GGUF_EMBEDDING_DATA");
    if (!directory)
        GTEST_SKIP() << "Set OV_GGUF_EMBEDDING_DATA for real embedding checkpoint validation";
    const auto base = std::filesystem::path(directory) / "llama-embed";
    std::ifstream file(base.string() + ".bin", std::ios::binary);
    ASSERT_TRUE(file);
    int32_t width = 0, count = 0;
    file.read(reinterpret_cast<char*>(&width), sizeof(width));
    file.read(reinterpret_cast<char*>(&count), sizeof(count));
    ASSERT_GT(width, 0);
    ASSERT_GT(count, 0);
    ASSERT_LE(count, 64);
    std::vector<int32_t> tokens(count);
    std::vector<float> expected(static_cast<size_t>(count) * width);
    file.read(reinterpret_cast<char*>(tokens.data()), tokens.size() * sizeof(int32_t));
    file.read(reinterpret_cast<char*>(expected.data()), expected.size() * sizeof(float));
    ASSERT_TRUE(file);
    ov::frontend::gguf::FrontEnd frontend;
    auto model = frontend.convert(frontend.load(base.string() + ".gguf"));
    ov::Core core;
    auto compiled = core.compile_model(model,
                                       "CPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::hint::dynamic_quantization_group_size(0),
                                       ov::inference_num_threads(4));
    auto request = compiled.create_infer_request();
    for (const auto& input : compiled.inputs()) {
        const auto name = input.get_any_name();
        if (name == "token_len_per_seq") {
            ov::Tensor lengths(ov::element::i64, {1});
            lengths.data<int64_t>()[0] = count;
            request.set_tensor(name, lengths);
        } else if (name == "self_kq_mask") {
            ov::Tensor mask(ov::element::f32, {1, 1, size_t(count), size_t(count)});
            for (int q = 0; q < count; ++q)
                for (int k = 0; k < count; ++k)
                    mask.data<float>()[q * count + k] = k <= q ? 0.f : -INFINITY;
            request.set_tensor(name, mask);
        } else {
            ASSERT_TRUE(name == "inp_tokens" || name == "inp_pos");
            ov::Tensor values(ov::element::i32, {1, 1, 1, size_t(count)});
            for (int i = 0; i < count; ++i)
                values.data<int32_t>()[i] = name == "inp_tokens" ? tokens[i] : i;
            request.set_tensor(name, values);
        }
    }
    request.infer();
    auto output = request.get_tensor("embeddings");
    ASSERT_EQ(output.get_shape(), (ov::Shape{size_t(count), size_t(width)}));
    const auto metric = ov_gguf_test::nmse(output.data<const float>(), expected.data(), expected.size());
    RecordProperty("nmse", std::to_string(metric.value()));
    ov_gguf_test::expect_nmse_below(metric, 1e-5);
}

class GGUFDecoderPagedAttentionParity : public ::testing::TestWithParam<const char*> {};

TEST_P(GGUFDecoderPagedAttentionParity, MatchesStatefulSDPAFullLogits) {
#if defined(OPENVINO_ARCH_ARM64)
    GTEST_SKIP() << "ARM64 PagedAttention does not support the FP16 KV caches required by this parity test";
#endif
    const bool gemma3n = std::string(GetParam()) == "gemma3n";
    const size_t attention_layers = gemma3n ? 5 : 4;
    const auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/arch_accuracy/" + GetParam() + ".npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    const auto vocab = ov_gguf_test::npz_array(arrays, "logits").shape.back();
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>(
        ov::frontend::gguf::GenAIExtension::InputMode::IDS_TO_LOGITS));
    auto model = frontend.convert(frontend.load(temporary.path));
    const auto check_contract = [&](const std::shared_ptr<ov::Model>& graph, bool paged) {
        size_t sdpa_count = 0, pa_count = 0;
        for (const auto& node : graph->get_ops()) {
            if (const auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node)) {
                ++sdpa_count;
                if (!gemma3n)
                    continue;
                EXPECT_EQ(sdpa->get_type_info(), ov::op::v13::ScaledDotProductAttention::get_type_info_static());
                for (size_t input = 0; input < 3; ++input)
                    EXPECT_EQ(sdpa->get_input_element_type(input), ov::element::f16);
                EXPECT_EQ(sdpa->get_output_element_type(0), ov::element::f16);
                bool converts_output_to_f32 = false;
                for (const auto& consumer : sdpa->output(0).get_target_inputs()) {
                    if (!ov::is_type<ov::op::v1::Transpose>(consumer.get_node()))
                        continue;
                    EXPECT_EQ(consumer.get_node()->get_output_element_type(0), ov::element::f16);
                    for (const auto& output_consumer : consumer.get_node()->output(0).get_target_inputs()) {
                        auto convert = ov::as_type<ov::op::v0::Convert>(output_consumer.get_node());
                        converts_output_to_f32 |= convert && convert->get_convert_element_type() == ov::element::f32;
                    }
                }
                EXPECT_TRUE(converts_output_to_f32);
            }
            if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
                ++pa_count;
                if (!gemma3n) {
                    EXPECT_EQ(pa->get_input_partial_shape(1)[1], 16);
                    EXPECT_EQ(pa->get_input_partial_shape(0)[1], 32);
                }
            }
        }
        EXPECT_EQ(sdpa_count, paged ? 0u : attention_layers);
        EXPECT_EQ(pa_count, paged ? attention_layers : 0u);
    };
    const auto compile = [](ov::Core& core, const std::shared_ptr<ov::Model>& graph) {
        return core.compile_model(graph,
                                  "CPU",
                                  ov::hint::inference_precision(ov::element::f32),
                                  ov::num_streams(1),
                                  ov::inference_num_threads(4),
                                  ov::hint::dynamic_quantization_group_size(0),
                                  ov::hint::kv_cache_precision(ov::element::f16));
    };
    const auto infer_sdpa = [&](ov::InferRequest& request, const std::vector<int64_t>& tokens, size_t past) {
        ov::Tensor ids(ov::element::i64, {1, tokens.size()});
        ov::Tensor positions(ov::element::i64, {1, tokens.size()});
        ov::Tensor mask(ov::element::i64, {1, past + tokens.size()});
        ov::Tensor beam(ov::element::i32, {1});
        *beam.data<int32_t>() = 0;
        std::copy(tokens.begin(), tokens.end(), ids.data<int64_t>());
        for (size_t i = 0; i < tokens.size(); ++i)
            positions.data<int64_t>()[i] = static_cast<int64_t>(past + i);
        std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
        request.set_tensor("input_ids", ids);
        request.set_tensor("position_ids", positions);
        request.set_tensor("attention_mask", mask);
        request.set_tensor("beam_idx", beam);
        request.infer();
        const auto output = request.get_tensor("logits");
        OPENVINO_ASSERT(output.get_element_type() == ov::element::f32);
        OPENVINO_ASSERT(output.get_shape() == ov::Shape({1, tokens.size(), vocab}));
        if (!gemma3n)
            return ov_gguf_test::last_position_logits(output);
        return std::vector<float>(output.data<const float>(), output.data<const float>() + output.get_size());
    };
    const std::vector<std::vector<int64_t>> schedule{{1, 2, 3}, {4}, {5, 6}};
    check_contract(model, false);
    ov::Core core;
    auto sdpa_compiled = compile(core, model);
    auto sdpa_request = sdpa_compiled.create_infer_request();
    std::vector<std::vector<float>> sdpa_logits;
    size_t sdpa_past = 0;
    for (const auto& tokens : schedule) {
        sdpa_logits.push_back(infer_sdpa(sdpa_request, tokens, sdpa_past));
        sdpa_past += tokens.size();
    }
    std::vector<std::vector<float>> cohere_prefill_logits;
    if (!gemma3n) {
        auto single_token_request = sdpa_compiled.create_infer_request();
        for (size_t i = 0; i < schedule.front().size(); ++i)
            cohere_prefill_logits.push_back(infer_sdpa(single_token_request, {schedule.front()[i]}, i));
    }
    const auto check_logits = [&](const std::vector<float>& output, size_t token, const std::vector<float>& expected) {
        ASSERT_GE(output.size(), token * vocab + expected.size());
        const auto metric = ov_gguf_test::nmse(output.data() + token * vocab, expected.data(), expected.size());
        ASSERT_TRUE(metric.all_finite());
        ASSERT_GT(metric.reference_norm(), 1e-12);
        EXPECT_LT(metric.value(), 1e-5) << "Consumer equivalence against CPU stateful SDPA: token=" << token;
    };
    if (!gemma3n) {
        auto batched = sdpa_compiled.create_infer_request();
        std::vector<ov::InferRequest> independent{sdpa_compiled.create_infer_request(),
                                                  sdpa_compiled.create_infer_request()};
        const std::vector<std::vector<std::vector<int64_t>>> batches{{{1, 2, 3}, {3, 2, 1}}, {{4}, {5}}};
        size_t past = 0;
        for (const auto& batch : batches) {
            const auto count = batch[0].size();
            ov::Tensor ids(ov::element::i64, {2, count});
            ov::Tensor positions(ov::element::i64, {2, count});
            ov::Tensor mask(ov::element::i64, {2, past + count});
            ov::Tensor beam(ov::element::i32, {2});
            for (size_t row = 0; row < batch.size(); ++row) {
                std::copy(batch[row].begin(), batch[row].end(), ids.data<int64_t>() + row * count);
                for (size_t i = 0; i < count; ++i)
                    positions.data<int64_t>()[row * count + i] = static_cast<int64_t>(past + i);
                beam.data<int32_t>()[row] = static_cast<int32_t>(row);
            }
            std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
            batched.set_tensor("input_ids", ids);
            batched.set_tensor("position_ids", positions);
            batched.set_tensor("attention_mask", mask);
            batched.set_tensor("beam_idx", beam);
            batched.infer();
            const auto logits = batched.get_tensor("logits");
            ASSERT_EQ(logits.get_shape(), (ov::Shape{2, count, vocab}));
            const auto actual = ov_gguf_test::last_position_logits(logits);
            for (size_t row = 0; row < batch.size(); ++row)
                check_logits(actual, row, infer_sdpa(independent[row], batch[row], past));
            past += count;
        }
    }
    const auto paged_offset = [&](size_t token, size_t step) {
        return token + schedule[step].size() - sdpa_logits[step].size() / vocab;
    };
    const auto run_sdpa_schedule = [&](ov::InferRequest& request) {
        size_t past = 0;
        for (size_t step = 0; step < schedule.size(); ++step) {
            SCOPED_TRACE("SDPA schedule step=" + std::to_string(step));
            check_logits(infer_sdpa(request, schedule[step], past), 0, sdpa_logits[step]);
            past += schedule[step].size();
        }
    };
    const auto states = sdpa_request.query_state();
    ASSERT_FALSE(states.empty());
    for (auto state : states)
        state.reset();
    run_sdpa_schedule(sdpa_request);
    auto fresh_sdpa_request = sdpa_compiled.create_infer_request();
    run_sdpa_schedule(fresh_sdpa_request);
    ov::Core fresh_core;
    auto restored = ov_gguf_test::reload_ir_model(model->clone());
    check_contract(restored, false);
    auto restored_request = compile(fresh_core, restored).create_infer_request();
    run_sdpa_schedule(restored_request);

    ASSERT_TRUE(ov::pass::SDPAToPagedAttention(false, false, false).run_on_model(model));
    check_contract(model, true);
    auto compiled = compile(core, model);
    const auto reset_caches = [&](ov::InferRequest& request) {
        size_t cache_count = 0;
        for (const auto& input : compiled.inputs()) {
            const auto name = input.get_any_name();
            if (name.find("key_cache.") != 0 && name.find("value_cache.") != 0)
                continue;
            auto shape = input.get_partial_shape();
            ASSERT_EQ(shape.rank(), 4);
            ASSERT_EQ(shape[2], 32);
            if (gemma3n) {
                ASSERT_EQ(input.get_element_type(), ov::element::f16);
            }
            shape[0] = 2;
            ASSERT_TRUE(shape.is_static());
            ov::Tensor tensor(input.get_element_type(), shape.get_shape());
            std::memset(tensor.data(), 0, tensor.get_byte_size());
            request.set_tensor(input, tensor);
            ++cache_count;
        }
        EXPECT_EQ(cache_count, 2 * attention_layers);
    };
    const auto infer = [&](ov::InferRequest& request,
                           const std::vector<std::vector<int64_t>>& tokens,
                           const std::vector<int32_t>& past,
                           const std::vector<int32_t>& blocks) {
        std::vector<int64_t> ids, positions;
        std::vector<int32_t> begins{0}, block_begins{0};
        int32_t max_context = 0;
        for (size_t sequence = 0; sequence < tokens.size(); ++sequence) {
            ids.insert(ids.end(), tokens[sequence].begin(), tokens[sequence].end());
            for (size_t i = 0; i < tokens[sequence].size(); ++i)
                positions.push_back(past[sequence] + static_cast<int64_t>(i));
            begins.push_back(static_cast<int32_t>(ids.size()));
            block_begins.push_back(static_cast<int32_t>(sequence + 1));
            max_context = std::max(max_context, past[sequence] + static_cast<int32_t>(tokens[sequence].size()));
        }
        for (const auto& input : compiled.inputs()) {
            const auto name = input.get_any_name();
            if (name.find("key_cache.") == 0 || name.find("value_cache.") == 0)
                continue;
            if (name == "input_ids" || name == "position_ids") {
                const auto& values = name == "input_ids" ? ids : positions;
                ov::Tensor tensor(input.get_element_type(), {values.size()});
                if (input.get_element_type() == ov::element::i64)
                    std::copy(values.begin(), values.end(), tensor.data<int64_t>());
                else
                    std::transform(values.begin(), values.end(), tensor.data<int32_t>(), [](int64_t value) {
                        return static_cast<int32_t>(value);
                    });
                request.set_tensor(input, tensor);
                continue;
            }
            std::vector<int32_t> values;
            if (name == "past_lens")
                values = past;
            else if (name == "subsequence_begins")
                values = begins;
            else if (name == "block_indices")
                values = blocks;
            else if (name == "block_indices_begins")
                values = block_begins;
            else if (name == "max_context_len")
                values = {max_context};
            else
                OPENVINO_THROW("Unexpected PagedAttention input: ", name);
            ov::Tensor tensor(ov::element::i32,
                              input.get_partial_shape().rank() == 0 ? ov::Shape{} : ov::Shape{values.size()});
            std::copy(values.begin(), values.end(), tensor.data<int32_t>());
            request.set_tensor(input, tensor);
        }
        request.infer();
        const auto output = request.get_tensor("logits");
        OPENVINO_ASSERT(output.get_element_type() == ov::element::f32);
        OPENVINO_ASSERT(output.get_size() == ids.size() * vocab);
        if (!gemma3n)
            OPENVINO_ASSERT(output.get_shape() == ov::Shape({ids.size(), 1, vocab}));
        return std::vector<float>(output.data<const float>(), output.data<const float>() + output.get_size());
    };
    auto request = compiled.create_infer_request();
    const auto run_schedule = [&](ov::InferRequest& current) {
        int32_t past = 0;
        for (size_t step = 0; step < schedule.size(); ++step) {
            SCOPED_TRACE("PA schedule step=" + std::to_string(step));
            const auto output = infer(current, {schedule[step]}, {past}, {0});
            check_logits(output, paged_offset(0, step), sdpa_logits[step]);
            if (step == 0) {
                for (size_t token = 0; token < cohere_prefill_logits.size(); ++token)
                    check_logits(output, token, cohere_prefill_logits[token]);
            }
            past += static_cast<int32_t>(schedule[step].size());
        }
    };
    reset_caches(request);
    run_schedule(request);
    check_logits(infer(request, {schedule.front()}, {0}, {0}), paged_offset(0, 0), sdpa_logits[0]);
    reset_caches(request);
    run_schedule(request);
    auto fresh_request = compiled.create_infer_request();
    reset_caches(fresh_request);
    run_schedule(fresh_request);
    reset_caches(request);
    check_logits(infer(request, {{1, 2, 3}}, {0}, {0}), paged_offset(0, 0), sdpa_logits[0]);
    const auto mixed = infer(request, {{4}, {1, 2, 3}}, {3, 0}, {0, 1});
    check_logits(mixed, paged_offset(0, 1), sdpa_logits[1]);
    check_logits(mixed, paged_offset(1, 0), sdpa_logits[0]);
    const auto continuation = infer(request, {{5, 6}, {4}}, {4, 3}, {0, 1});
    check_logits(continuation, paged_offset(0, 2), sdpa_logits[2]);
    check_logits(continuation, paged_offset(2, 1), sdpa_logits[1]);
}

INSTANTIATE_TEST_SUITE_P(Architectures, GGUFDecoderPagedAttentionParity, ::testing::Values("cohere2", "gemma3n"));

TEST_P(GGUFArchitectureAccuracy, PrefillAndCachedDecodeMatchLlamaCPU) {
    const char* override_dir = std::getenv("OV_GGUF_ACCURACY_DATA");
    const bool legacy_hadamard = std::string(GetParam()) == "qwen3next-legacy-hadamard";
    // Keeps the exact llama.cpp attention soft cap, which the default adaptation drops.
    const bool exact_soft_cap = std::string(GetParam()) == "gemma2-exact-softcap";
    const bool bundled_only = legacy_hadamard || exact_soft_cap;
    const std::string fixture_family = legacy_hadamard ? "qwen3next-legacy" : exact_soft_cap ? "gemma2" : GetParam();
    const bool inkling = std::string(GetParam()).find("inkling2") == 0;
    const bool mamba = inkling || std::string(GetParam()).find("mamba2") == 0 ||
                       std::string(GetParam()) == "nemotron_h" || std::string(GetParam()).find("lfm2") == 0 ||
                       std::string(GetParam()).find("lfm3") == 0;
    const bool lfm2 = std::string(GetParam()).find("lfm2") == 0 || std::string(GetParam()).find("lfm3") == 0;
    const auto directory = override_dir && !bundled_only
                               ? std::filesystem::path(override_dir)
                               : std::filesystem::path(ov_gguf_test::test_data_dir()) / "arch_accuracy";
    ASSERT_TRUE(std::filesystem::exists(directory)) << "Missing architecture reference data: " << directory;
    const auto base = directory / fixture_family;
    const bool real_checkpoint = override_dir && !bundled_only && !std::filesystem::exists(base.string() + ".npz");
    const bool gemma3n_fixture = !real_checkpoint && GetParam() == std::string("gemma3n");
    // By default GenAI Gemma2 graphs use SDPA without the attention soft cap, as Optimum IRs do. The
    // fixture's cap of 2 is much stronger than the cap of 50 in real checkpoints.
    const bool gemma2_fixture = !real_checkpoint && GetParam() == std::string("gemma2");
    // Gemma3n half attention rounding differs across CPU kernels and the nonflash llama.cpp oracle.
#if defined(OPENVINO_ARCH_ARM64)
    const double base_tolerance = gemma3n_fixture ? 3e-4 : 1e-5;
#else
    const double base_tolerance = gemma3n_fixture ? 2e-5 : 1e-5;
#endif
    const double nmse_tolerance = gemma2_fixture ? 1e-3 : base_tolerance;
    const bool require_top1 = gemma3n_fixture || gemma2_fixture;
    std::vector<std::vector<int64_t>> schedule{{1, 2, 3}, {4}, {5, 6}};
    std::vector<float> reference;
    std::vector<float> draft_features;
    size_t draft_width = 0;
    std::vector<float> deepstack_reference;
    size_t deepstack_layers = 0, hidden_width = 0;
    int32_t vocab = 0;
    std::string model_path = base.string() + ".gguf";
    std::unique_ptr<ov_gguf_test::TemporaryGguf> temporary;
    if (real_checkpoint) {
        std::ifstream file(base.string() + ".bin", std::ios::binary);
        ASSERT_TRUE(file) << base;
        file.read(reinterpret_cast<char*>(&vocab), sizeof(vocab));
        ASSERT_GT(vocab, 6);
        ASSERT_LT(vocab, 1000000);
        std::ifstream token_file(base.string() + ".bin.tokens");
        if (token_file) {
            schedule.clear();
            size_t count = 0;
            while (token_file >> count) {
                ASSERT_GT(count, 0);
                ASSERT_LE(count, 4096);
                std::vector<int64_t> ids(count);
                for (auto& token : ids)
                    ASSERT_TRUE(token_file >> token);
                schedule.push_back(std::move(ids));
            }
        }
        ASSERT_FALSE(schedule.empty());
        reference.resize(schedule.size() * vocab);
        file.read(reinterpret_cast<char*>(reference.data()), reference.size() * sizeof(float));
        ASSERT_TRUE(file);
        // Split checkpoints discover sibling shards from the first shard's canonical filename.
        model_path = std::filesystem::canonical(model_path).string();
    } else {
        const auto arrays = cnpy::npz_load(base.string() + ".npz");
        const auto array = [&](const std::string& name) -> const cnpy::NpyArray& {
            return ov_gguf_test::npz_array(arrays, name);
        };
        const auto& logits = array("logits");
        ASSERT_EQ(logits.shape.size(), 2);
        ASSERT_EQ(logits.shape[0], 3);
        vocab = static_cast<int32_t>(logits.shape[1]);
        const auto* values = logits.data<float>();
        reference.assign(values, values + 3 * vocab);
        if (const auto it = std::find_if(arrays.begin(),
                                         arrays.end(),
                                         [](const auto& item) {
                                             return item.first == "deepstack";
                                         });
            it != arrays.end()) {
            deepstack_layers = it->second.shape[1];
            hidden_width = it->second.shape[2];
            deepstack_reference.assign(it->second.data<float>(), it->second.data<float>() + it->second.num_vals);
        }
        if (std::any_of(arrays.begin(), arrays.end(), [](const auto& item) {
                return item.first == "hidden_states";
            })) {
            const auto& features = array("hidden_states");
            draft_width = features.shape[1];
            draft_features.assign(features.data<float>(), features.data<float>() + features.num_vals);
        }
        temporary = std::make_unique<ov_gguf_test::TemporaryGguf>(array("model"));
        model_path = temporary->path;
    }
    ov::frontend::gguf::FrontEnd fe;
    register_deferred_decoder(fe, fixture_family);
    using GenAIExtension = ov::frontend::gguf::GenAIExtension;
    auto extension = std::make_shared<GenAIExtension>(deepstack_layers ? GenAIExtension::InputMode::EMBEDS_TO_LOGITS
                                                                       : GenAIExtension::InputMode::IDS_TO_LOGITS);
    if (!exact_soft_cap)
        fe.add_extension(extension);
    std::shared_ptr<ov::Model> model;
    if (legacy_hadamard) {
        using namespace ov::frontend::gguf;
        auto loaded = get_gguf_data(model_path);
        auto& metadata = std::get<0>(loaded);
        auto& weights = std::get<1>(loaded);
        const std::vector<std::string> names{"blk.0.ssm_in.weight", "blk.0.ssm_ba.weight"};
        constexpr size_t block_size = 8;
        // The symmetric, self-inverse rotation preserves the original reference logits.
        for (const auto& name : names) {
            auto& weight = weights.at(name);
            ASSERT_EQ(weight.data.get_element_type(), ov::element::f32);
            ASSERT_EQ(weight.shape.size(), 2u);
            const auto width = weight.shape[1];
            ASSERT_EQ(width % block_size, 0u);
            ov::Tensor rotated(ov::element::f32, weight.shape);
            const auto* original = weight.data.data<const float>();
            auto* transformed = rotated.data<float>();
            for (size_t row = 0; row < weight.shape[0]; ++row) {
                for (size_t base = 0; base < width; base += block_size) {
                    for (size_t col = 0; col < block_size; ++col) {
                        float sum = 0.f;
                        for (size_t k = 0; k < block_size; ++k) {
                            const auto bits = col & k;
                            const auto parity = ((bits & 1) + ((bits >> 1) & 1) + ((bits >> 2) & 1)) % 2;
                            sum += (parity ? -1.f : 1.f) * original[row * width + base + k];
                        }
                        transformed[row * width + base + col] = sum / std::sqrt(static_cast<float>(block_size));
                    }
                }
            }
            weight = GgufWeight(rotated);
            weight.source_name = name;
        }
        const auto scalar = [](uint32_t value) {
            ov::Tensor tensor(ov::element::u32, ov::Shape{});
            *tensor.data<uint32_t>() = value;
            return tensor;
        };
        metadata["prism.hadamard.version"] = scalar(1);
        metadata["prism.hadamard.block_size"] = scalar(block_size);
        metadata["prism.hadamard.transform"] = std::string("normalized-sylvester-walsh-hadamard");
        metadata["prism.hadamard.axis"] = std::string("input-last-dimension");
        metadata["prism.hadamard.sign_mode"] = std::string("identity");
        metadata["prism.hadamard.weight_names"] = names;
        detail::MetadataStore store{metadata};
        detail::WeightStore tensors{weights};
        const GgufMetadata metadata_view(store);
        const auto parameters = resolve_decoder_parameters(metadata_view, RopeMode::Neox);
        const BuildContext context{metadata_view, parameters.architecture, &tensors};
        DecoderBuilder builder(context, parameters);
        std::shared_ptr<GgufDecoder> decoder = std::make_shared<GgufBuilderDecoder>(builder.build());
        model = fe.convert(fe.load(decoder));
    } else if (exact_soft_cap) {
        ov::frontend::gguf::GenAIAdaptOptions options;
        options.keep_attention_soft_cap = true;
        model = ov::frontend::gguf::adapt_to_genai(fe.convert(fe.load(model_path)), options).at("language");
    } else {
        model = fe.convert(fe.load(model_path));
    }
    if (mamba) {
        EXPECT_EQ(model->input("input_ids").get_partial_shape(), (ov::PartialShape{lfm2 ? -1 : 1, -1}));
        EXPECT_NO_THROW(model->input("beam_idx"));
    }
    const char* device_override = std::getenv("OV_GGUF_ACCURACY_DEVICE");
    const std::string device = real_checkpoint && device_override ? device_override : "CPU";
    RecordProperty("device", device);
    ov::Core core;
    if (const auto type = ov_gguf_test::unsupported_sparse_attention_op(model, device); !type.empty())
        GTEST_SKIP() << "The " << device << " plugin does not support " << type;
    ov::AnyMap config{ov::num_streams(1),
                      ov::hint::dynamic_quantization_group_size(0),
                      ov::hint::kv_cache_precision(ov::element::f16)};
    if (device == "CPU") {
        config.insert(ov::hint::inference_precision(ov::element::f32));
        config.insert(ov::inference_num_threads(4));
    }
    auto compiled = core.compile_model(model, device, config);
    auto request = compiled.create_infer_request();
    ov::InferRequest lookup;
    if (!real_checkpoint && GetParam() == std::string("eagle3-mapped")) {
        auto mapping = ov::as_type_ptr<ov::op::v0::Constant>(
            model->output("d2t").get_node()->input_value(0).get_node_shared_ptr());
        ASSERT_TRUE(mapping);
        const auto values = mapping->cast_vector<int64_t>();
        ASSERT_EQ(values.size(), 16u);
        for (size_t i = 0; i < values.size(); ++i)
            EXPECT_EQ(values[i], static_cast<int64_t>(2 * i));
    }
    if (deepstack_layers)
        lookup = core.compile_model(extension->get_embedding_model(), "CPU").create_infer_request();
    const auto infer = [&](const std::vector<int64_t>& tokens, size_t past) {
        const auto count = tokens.size();
        const auto attention_count = std::string(GetParam()).find("dflash") == 0 ? 2 * count : count;
        ov::Tensor ids(ov::element::i64, {1, count});
        ov::Tensor positions(ov::element::i64, {1, attention_count});
        ov::Tensor mask(ov::element::i64, {1, past + attention_count});
        ov::Tensor beam(ov::element::i32, {1});
        *beam.data<int32_t>() = 0;
        for (size_t i = 0; i < count; ++i) {
            ids.data<int64_t>()[i] = tokens[i];
        }
        for (size_t i = 0; i < attention_count; ++i)
            positions.data<int64_t>()[i] = static_cast<int64_t>(past + i);
        std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
        if (deepstack_layers) {
            lookup.set_tensor("input_ids", ids);
            lookup.infer();
            request.set_tensor("inputs_embeds", lookup.get_output_tensor());
            ov::Tensor media_mask(ov::element::boolean, {1, count});
            std::fill_n(media_mask.data<bool>(), count, true);
            ov::Tensor features(ov::element::f32, {deepstack_layers, count, hidden_width});
            for (size_t l = 0; l < deepstack_layers; ++l)
                for (size_t t = 0; t < count; ++t)
                    for (size_t d = 0; d < hidden_width; ++d)
                        features.data<float>()[(l * count + t) * hidden_width + d] =
                            deepstack_reference[((past + t) * deepstack_layers + l) * hidden_width + d];
            request.set_tensor("deepstack_visual_embeds", features);
            request.set_tensor("visual_pos_masks", media_mask);
            ov::Tensor multimodal_positions(ov::element::i64, {3, 1, count});
            for (size_t section = 0; section < 3; ++section)
                for (size_t t = 0; t < count; ++t)
                    multimodal_positions.data<int64_t>()[section * count + t] = past + t;
            request.set_tensor("position_ids", multimodal_positions);
        } else {
            request.set_tensor("input_ids", ids);
            request.set_tensor("position_ids", positions);
        }
        if (draft_width) {
            ov::Tensor hidden(ov::element::f32, {1, count, draft_width});
            std::copy_n(draft_features.data() + past * draft_width, hidden.get_size(), hidden.data<float>());
            request.set_tensor("hidden_states", hidden);
        }
        request.set_tensor("attention_mask", mask);
        if (std::any_of(compiled.inputs().begin(), compiled.inputs().end(), [](const ov::Output<const ov::Node>& p) {
                return p.get_names().count("beam_idx");
            }))
            request.set_tensor("beam_idx", beam);
        request.infer();
        return request.get_tensor("logits");
    };
    size_t past = 0;
    size_t step = 0;
    size_t matching_tokens = 0;
    for (const auto& tokens : schedule) {
        SCOPED_TRACE("past=" + std::to_string(past) + ", tokens=" + std::to_string(tokens.size()));
        const auto result = infer(tokens, past);
        ASSERT_EQ(result.get_element_type(), ov::element::f32);
        ASSERT_GE(result.get_size(), static_cast<size_t>(vocab));
        const auto* actual = result.data<const float>() + result.get_size() - vocab;
        const auto* expected = reference.data() + step++ * vocab;
        std::vector<float> mapped_actual, mapped_expected;
        if (GetParam() == std::string("dflash-mapped")) {
            for (int row = 0; row < vocab; ++row) {
                if (row % 2) {
                    EXPECT_EQ(actual[row], -std::numeric_limits<float>::infinity());
                    EXPECT_EQ(expected[row], -std::numeric_limits<float>::infinity());
                } else {
                    mapped_actual.push_back(actual[row]);
                    mapped_expected.push_back(expected[row]);
                }
            }
        }
        const auto metric =
            mapped_actual.empty()
                ? ov_gguf_test::nmse(actual, expected, static_cast<size_t>(vocab))
                : ov_gguf_test::nmse(mapped_actual.data(), mapped_expected.data(), mapped_actual.size());
        ASSERT_TRUE(metric.all_finite());
        ASSERT_GT(metric.reference_norm(), 1e-12) << "Reference must contain nonzero logits";
        const auto predicted = std::max_element(actual, actual + vocab) - actual;
        const auto wanted = std::max_element(expected, expected + vocab) - expected;
        matching_tokens += predicted == wanted;
        RecordProperty("top1_match_step_" + std::to_string(step), predicted == wanted ? 1 : 0);
        RecordProperty("nmse_step_" + std::to_string(step), std::to_string(metric.value()));
        if (real_checkpoint) {
            // Real checkpoints can use different quantization arithmetic. Check the first prediction
            // and continuation agreement; keep their full-logit metrics in the XML report.
            if (step == 1) {
                EXPECT_EQ(predicted, wanted);
            }
        } else {
            EXPECT_LT(metric.value(), nmse_tolerance) << "Normalized MSE against llama.cpp CPU";
            if (require_top1) {
                EXPECT_EQ(predicted, wanted);
            }
        }
        past += tokens.size();
    }
    if (mamba || std::string(GetParam()) == "afmoe" || std::string(GetParam()).find("qwen4exp") == 0) {
        const auto states = request.query_state();
        ASSERT_FALSE(states.empty());
        for (auto state : states)
            state.reset();
        const auto logits = infer(schedule.front(), 0);
        const auto* actual = logits.data<const float>() + logits.get_size() - vocab;
        const auto metric = ov_gguf_test::nmse(actual, reference.data(), static_cast<size_t>(vocab));
        ASSERT_TRUE(metric.all_finite());
        ASSERT_GT(metric.reference_norm(), 1e-12);
        if (real_checkpoint)
            EXPECT_EQ(std::max_element(actual, actual + vocab) - actual,
                      std::max_element(reference.begin(), reference.begin() + vocab) - reference.begin());
        else
            EXPECT_LT(metric.value(), 1e-5) << "Fresh prefill after resetting states";
    }
    if (real_checkpoint) {
        EXPECT_GE(matching_tokens * 10, schedule.size() * 9) << "Fewer than 90% of greedy choices match";
    }
}

INSTANTIATE_TEST_SUITE_P(Architectures,
                         GGUFArchitectureAccuracy,
                         ::testing::Values("inkling2",
                                           "inkling2-loop",
                                           "inkling2-loop-varying",
                                           "qwen35",
                                           "qwen4exp",
                                           "qwen4exp-tied",
                                           "qwen3next",
                                           "qwen3next-legacy",
                                           "qwen3next-legacy-hadamard",
                                           "qwen3vl",
                                           "qwen3vl-deepstack",
                                           "qwen3vlmoe",
                                           "qwen3tts",
                                           "cohere2",
                                           "gemma3n",
                                           "eagle3",
                                           "eagle3-mapped",
                                           "eagle3-fc-q4_1",
                                           "dflash",
                                           "dflash-fc-q4_1",
                                           "dflash-post",
                                           "dflash-shared",
                                           "dflash-mapped",
                                           "afmoe",
                                           "qwen35-zero-scales",
                                           "lfm2",
                                           "lfm2-tied",
                                           "lfm2-swa",
                                           "lfm2-attention-first",
                                           "lfm2moe",
                                           "lfm2moe-all-experts",
                                           "lfm3",
                                           "lfm3-plain",
                                           "lfm3-attention-first",
                                           "lfm3-wide-query",
                                           "bonsai2-hadamard",
                                           "qwen35-mixed",
                                           "qwen35moe",
                                           "qwen35moe-fused",
                                           "gemma4-mqa",
                                           "gemma4-moe",
                                           "gemma4-ple",
                                           "nemotron_h",
                                           "mamba2",
                                           "mamba2-tied",
                                           "llama",
                                           "qwen2",
                                           "qwen3",
                                           "phi3",
                                           "minicpm",
                                           "minicpm-default",
                                           "olmoe",
                                           "hunyuan-dense",
                                           "hunyuan-moe",
                                           "exaone-moe",
                                           "exaone-moe-nextn",
                                           "glm4moe",
                                           "jais2",
                                           "minimax-m2",
                                           "plamo3",
                                           "qwen3moe",
                                           "gemma",
                                           "gemma2",
                                           "gemma2-exact-softcap",
                                           "gemma3",
                                           "exaone4",
                                           "ernie4_5-moe",
                                           "bailingmoe2",
                                           "maincoder",
                                           "mistral3",
                                           "smollm3",
                                           "spark2_5",
                                           "mellum",
                                           "mellum-yarn",
                                           "mellum-yarn-logmul",
                                           "flint",
                                           "flint-rescale",
                                           "muse-glimmer",
                                           "deepseek2-ocr",
                                           "devstral-small",
                                           "devstral-small2",
                                           "devstral2"),
                         [](const ::testing::TestParamInfo<const char*>& info) {
                             std::string name = info.param;
                             std::replace(name.begin(), name.end(), '-', '_');
                             return name;
                         });
}  // namespace

class GGUFLFM2VocoderAccuracy : public ::testing::TestWithParam<const char*> {};

TEST_P(GGUFLFM2VocoderAccuracy, DepthformerFeedbackAndCodecMatchLiquidReference) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/lfm2_speech.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, GetParam()));
    ov::frontend::gguf::FrontEnd frontend;
    auto model = frontend.convert(frontend.load(temporary.path));
    EXPECT_EQ(model->get_rt_info().at("gguf_architecture").as<std::string>(), "lfm2.audio_vocoder");
    auto request = ov::Core{}
                       .compile_model(model,
                                      "CPU",
                                      ov::hint::inference_precision(ov::element::f32),
                                      ov::hint::dynamic_quantization_group_size(0))
                       .create_infer_request();
    for (const auto& [input, reference] :
         std::vector<std::pair<std::string, std::string>>{{"audio.hidden_states", "hidden"},
                                                          {"audio.depth_codes", "depth_codes"},
                                                          {"audio.codes", "codes"}}) {
        const auto& array = ov_gguf_test::npz_array(arrays, reference);
        ov::Tensor tensor(reference == "hidden" ? ov::element::f32 : ov::element::i32, array.shape);
        std::memcpy(tensor.data(), array.data<char>(), tensor.get_byte_size());
        request.set_tensor(input, tensor);
    }
    request.infer();
    for (const auto& [output, reference] :
         std::vector<std::pair<std::string, std::string>>{{"audio.depth_logits", "logits"},
                                                          {"audio.feedback", "feedback"},
                                                          {"audio.codec_features", "codec"}}) {
        const auto actual = request.get_tensor(output);
        const auto& expected = ov_gguf_test::npz_array(arrays, reference);
        ASSERT_EQ(actual.get_size(), expected.num_vals) << output;
        ov_gguf_test::expect_nmse_below(
            ov_gguf_test::nmse(actual.data<const float>(), expected.data<float>(), actual.get_size()),
            1e-5);
    }
}

INSTANTIATE_TEST_SUITE_P(ArchitectureNames, GGUFLFM2VocoderAccuracy, ::testing::Values("model", "publisher_model"));

TEST(GGUFLFM2SpeechAccuracy, DetokenizerPreservesAllFramesAcrossSlidingWindow) {
    auto arrays = cnpy::npz_load(ov_gguf_test::test_data_dir() + "/lfm2_detokenizer.npz");
    const ov_gguf_test::TemporaryGguf temporary(ov_gguf_test::npz_array(arrays, "model"));
    ov::frontend::gguf::FrontEnd frontend;
    frontend.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>(
        ov::frontend::gguf::GenAIExtension::InputMode::EMBEDS_TO_LOGITS));
    auto model = frontend.convert(frontend.load(temporary.path));
    auto request = ov::Core{}
                       .compile_model(model,
                                      "CPU",
                                      ov::hint::inference_precision(ov::element::f32),
                                      ov::hint::dynamic_quantization_group_size(0),
                                      ov::hint::kv_cache_precision(ov::element::f32))
                       .create_infer_request();
    const auto& source = ov_gguf_test::npz_array(arrays, "embeds");
    for (size_t frames : {18, 37, 18}) {
        SCOPED_TRACE(frames);
        request.reset_state();
        ov::Tensor embeds(ov::element::f32, {1, frames, 32}), mask(ov::element::i64, {1, frames}),
            positions(ov::element::i64, {1, frames}), beam(ov::element::i32, {1});
        std::memcpy(embeds.data(), source.data<char>(), embeds.get_byte_size());
        std::fill_n(mask.data<int64_t>(), frames, 1);
        for (size_t i = 0; i < frames; ++i)
            positions.data<int64_t>()[i] = i;
        beam.data<int32_t>()[0] = 0;
        request.set_tensor("inputs_embeds", embeds);
        request.set_tensor("attention_mask", mask);
        request.set_tensor("position_ids", positions);
        request.set_tensor("beam_idx", beam);
        request.infer();
        const auto actual = request.get_tensor("logits");
        ASSERT_EQ(actual.get_shape(), (ov::Shape{1, frames, 1282}));
        ov_gguf_test::expect_nmse_below(ov_gguf_test::nmse(actual.data<const float>(),
                                                           ov_gguf_test::npz_array(arrays, "spectral").data<float>(),
                                                           actual.get_size()),
                                        1e-5);
    }
}
