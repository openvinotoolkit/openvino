// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "pa_compiled_model.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <unordered_set>

#include "common_test_utils/test_assertions.hpp"
#include "llm_test_helpers.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/util/op_types.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/intel_npu/properties.hpp"
#include "util.hpp"

namespace {

using ov::npuw::PACompiledModel;

std::string str(const ov::AnyMap& config, const char* key) {
    return config.at(key).as<std::string>();
}

ov::npuw::util::NPUDesc npu_with_compiler_dq() {
    ov::npuw::util::NPUDesc desc;
    desc.arch = "4000";
    desc.max_tiles = 6;
    desc.compiler_dq = true;
    desc.compiler_matmul_gate = true;
    return desc;
}

TEST(PAVariantConfig, PartitionsThePAOpsOffNPU) {
    const auto config = PACompiledModel::make_variant_config({}, "CPU", "bank0", std::nullopt);

    EXPECT_EQ(str(config, "NPUW_DEVICES"), "NPU,CPU");
    EXPECT_EQ(str(config, "NPUW_ONLINE_PIPELINE"), "REP");
    EXPECT_EQ(str(config, "NPUW_ONLINE_ISOLATE"), "Op:PagedAttentionExtension/pa");
    EXPECT_EQ(str(config, "NPUW_ONLINE_AVOID"), "Op:PagedAttentionExtension/NPU");
    EXPECT_EQ(str(config, "NPUW_ONLINE_KEEP_BLOCKS_TAGGED"), "pa");
    EXPECT_EQ(str(config, "NPUW_FOLD"), "YES");
    EXPECT_EQ(str(config, "NPUW_ONLINE_NO_FOLD"), "pa");
    EXPECT_EQ(str(config, "NPUW_WEIGHTS_BANK"), "bank0");
    EXPECT_EQ(str(config, "NPU_COMPILATION_MODE_PARAMS"),
              "compute-layers-with-higher-precision=Sqrt,Power,ReduceMean,Add_RMSNorm");
}

// A GPU takes f32 links.
TEST(PAVariantConfig, SendsThePAOpsToTheGPUWithF32Links) {
    const auto config = PACompiledModel::make_variant_config({}, "GPU", "bank0", std::nullopt);

    EXPECT_EQ(str(config, "NPUW_DEVICES"), "NPU,GPU");
    EXPECT_EQ(str(config, "NPUW_ONLINE_AVOID"), "Op:PagedAttentionExtension/NPU");
    EXPECT_EQ(str(config, "NPUW_F16IC"), "NO");
    EXPECT_EQ(str(config, "NPUW_ONLINE_NO_FOLD"), "pa");
}

TEST(PAVariantConfig, KeepsThePAOpsOnNPU) {
    const auto config = PACompiledModel::make_variant_config({}, "NPU", "bank0", std::nullopt);

    EXPECT_EQ(str(config, "NPUW_DEVICES"), "NPU,CPU");
    EXPECT_EQ(str(config, "NPUW_ONLINE_ISOLATE"), "Op:PagedAttentionExtension/pa");
    EXPECT_EQ(config.count("NPUW_ONLINE_AVOID"), 0u);
    EXPECT_EQ(str(config, "NPUW_ONLINE_KEEP_BLOCKS_TAGGED"), "pa");
    EXPECT_EQ(config.count("NPUW_ONLINE_NO_FOLD"), 0u);
}

TEST(PAVariantConfig, TreatsAnIndexedGPUAsAGPU) {
    const auto config = PACompiledModel::make_variant_config({}, "GPU.1", "bank0", std::nullopt);

    EXPECT_EQ(str(config, "NPUW_DEVICES"), "NPU,GPU.1");
    EXPECT_EQ(str(config, "NPUW_F16IC"), "NO");
}

TEST(PAVariantConfig, StartsFromTheLLMPathNPUDefaults) {
    for (const auto& npudesc : {std::optional<ov::npuw::util::NPUDesc>{}, std::make_optional(npu_with_compiler_dq())}) {
        const auto defaults = ov::npuw::util::get_default_common_config(npudesc);
        const auto config = PACompiledModel::make_variant_config({}, "CPU", "bank0", npudesc);
        for (const auto& [key, value] : defaults) {
            if (key == "NPUW_DEVICES" || key == "NPUW_SLICE_OUT") {
                continue;
            }
            ASSERT_EQ(config.count(key), 1u) << key;
            EXPECT_EQ(config.at(key).as<std::string>(), value.as<std::string>()) << key;
        }
        // A variant returns the hidden states of all its tokens.
        EXPECT_EQ(config.count("NPUW_SLICE_OUT"), 0u);
    }

    const auto config = PACompiledModel::make_variant_config({}, "CPU", "bank0", npu_with_compiler_dq());
    EXPECT_EQ(str(config, "NPUW_DQ"), "YES");
    EXPECT_EQ(str(config, "NPU_COMPILER_DYNAMIC_QUANTIZATION"), "YES");
    EXPECT_EQ(str(config, "NPUW_FUNCALL_ASYNC"), "YES");
    EXPECT_EQ(str(config, "NPU_TILES"), "6");
}

TEST(PAVariantConfig, ForwardsTheCallerPropertiesButNotTheDeviceId) {
    const ov::AnyMap properties = {{"DEVICE_ID", "0"},
                                   {"NPUW_SUBMODEL_DEVICE", "0:CPU"},
                                   {"NPUW_DUMP_SUBS", "YES"},
                                   {"KV_CACHE_PRECISION", "f16"}};
    const auto config = PACompiledModel::make_variant_config(properties, "CPU", "bank1", std::nullopt);

    // The id names an NPU, and NPUW would hand it to the PA device as well.
    EXPECT_EQ(config.count("DEVICE_ID"), 0u);
    EXPECT_EQ(str(config, "NPUW_SUBMODEL_DEVICE"), "0:CPU");
    EXPECT_EQ(str(config, "NPUW_DUMP_SUBS"), "YES");
    EXPECT_EQ(str(config, "KV_CACHE_PRECISION"), "f16");
}

TEST(PAVariantConfig, CallerPropertiesOverrideTheDefaults) {
    const ov::AnyMap properties = {{"NPUW_DEVICES", "CPU"},
                                   {"NPUW_ONLINE_AVOID", "Op:Select/NPU"},
                                   {"NPUW_WEIGHTS_BANK", "caller"}};
    const auto config = PACompiledModel::make_variant_config(properties, "CPU", "bank2", std::nullopt);

    EXPECT_EQ(str(config, "NPUW_DEVICES"), "CPU");
    EXPECT_EQ(str(config, "NPUW_ONLINE_AVOID"), "Op:Select/NPU");
    EXPECT_EQ(str(config, "NPUW_ONLINE_ISOLATE"), "Op:PagedAttentionExtension/pa");
    // The variants share the bank the front-end chose.
    EXPECT_EQ(str(config, "NPUW_WEIGHTS_BANK"), "bank2");
}

TEST(PAVariantConfig, CallerCompilationModeParamsExtendTheDefaults) {
    const ov::AnyMap properties = {
        {"NPU_COMPILATION_MODE_PARAMS", "compute-layers-with-higher-precision=MVN optimization-level=3"}};
    const auto config = PACompiledModel::make_variant_config(properties, "CPU", "bank3", std::nullopt);

    const auto params = str(config, "NPU_COMPILATION_MODE_PARAMS");
    EXPECT_NE(params.find("Add_RMSNorm"), std::string::npos) << params;
    EXPECT_NE(params.find("MVN"), std::string::npos) << params;
    EXPECT_NE(params.find("optimization-level=3"), std::string::npos) << params;
}

// The synthetic LLM as the GenAI CB pipeline hands it to a device: PA ops on
// the caches, and the LM head behind a Gather of the sampled token rows.
std::shared_ptr<ov::Model> make_pipeline_pa_model(
    const ov::test::npuw::LLMConfig& cfg = ov::test::npuw::make_test_model_config()) {
    auto model = ov::test::npuw::build_llm_test_model(cfg);
    ov::pass::Manager manager;
    manager.register_pass<ov::pass::SDPAToPagedAttention>();
    manager.run_passes(model);

    std::shared_ptr<ov::Node> lm_head = model->output("logits").get_node()->input_value(0).get_node_shared_ptr();
    while (!ov::is_type<ov::op::v0::MatMul>(lm_head)) {
        lm_head = lm_head->input_value(0).get_node_shared_ptr();
    }
    auto sampled = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    sampled->set_friendly_name("sampled_tokens_indices");
    sampled->output(0).get_tensor().set_names({"sampled_tokens_indices"});
    auto rows = std::make_shared<ov::op::v8::Gather>(lm_head->input_value(0),
                                                     sampled,
                                                     ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    lm_head->input(0).replace_source_output(rows);
    model->add_parameters({sampled});
    model->validate_nodes_and_infer_types();
    return model;
}

// The layers of a variant take the tokens second, like the NPUW LLM models,
// the PA ops still take them first, and the logits keep their shape.
TEST(PAVariantModel, TakesTheTokensSecond) {
    constexpr std::size_t tokens = 8;
    const auto pa_model = make_pipeline_pa_model();
    const auto model = PACompiledModel::prepare_variant_model(pa_model);
    model->reshape({{"input_ids", ov::PartialShape{1, tokens}}, {"position_ids", ov::PartialShape{1, tokens}}});

    EXPECT_EQ(model->output("logits").get_partial_shape(), pa_model->output("logits").get_partial_shape());
    std::size_t pa_ops = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            ++pa_ops;
            for (std::size_t i = 0; i < 3; ++i) {
                ASSERT_EQ(node->get_input_shape(i).size(), 2u);
                EXPECT_EQ(node->get_input_shape(i)[0], tokens);
            }
        } else if (ov::is_type<ov::op::v0::MatMul>(node) || ov::is_type<ov::op::v1::Multiply>(node) ||
                   ov::is_type<ov::op::v1::Add>(node)) {
            for (const auto& input : node->inputs()) {
                const auto& shape = input.get_partial_shape();
                EXPECT_FALSE(shape.is_static() && shape.size() >= 3 && shape[0] == tokens) << node << " " << shape;
            }
        }
    }
    EXPECT_GT(pa_ops, 0u);
}

// A Gemma model adds per-layer embeddings to its layers and has their shape all
// dynamic. A variant takes them as [1, tokens, layers, size], like its tokens.
TEST(PAVariantModel, TakesThePerLayerInputsTokensSecond) {
    constexpr std::size_t layers = 2;
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    const auto pa_model = make_pipeline_pa_model(cfg);
    const auto hidden = static_cast<int64_t>(cfg.hidden_size);

    // What reads the embeddings reads them with the per-layer ones added.
    const auto embeds = pa_model->input("inputs_embeds").get_target_inputs().begin()->get_node()->output(0);
    const auto readers = embeds.get_target_inputs();
    auto per_layer = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, -1, -1, hidden});
    per_layer->set_friendly_name("per_layer_inputs");
    per_layer->output(0).get_tensor().set_names({"per_layer_inputs"});
    const auto projection = ov::op::v0::Constant::create(ov::element::f32, {1, 1, layers, cfg.hidden_size}, {1.f});
    const auto projected = std::make_shared<ov::op::v1::Multiply>(per_layer, projection);
    const auto summed =
        std::make_shared<ov::op::v1::ReduceSum>(projected, ov::op::v0::Constant::create(ov::element::i64, {}, {2}));
    const auto mixed = std::make_shared<ov::op::v1::Add>(embeds, summed);
    for (const auto& reader : readers) {
        reader.replace_source_output(mixed);
    }
    pa_model->add_parameters({per_layer});
    pa_model->validate_nodes_and_infer_types();

    const auto model = PACompiledModel::prepare_variant_model(pa_model);
    ASSERT_NE(model, nullptr);
    EXPECT_EQ(model->input("per_layer_inputs").get_partial_shape(),
              (ov::PartialShape{1, -1, static_cast<int64_t>(layers), hidden}));
    EXPECT_EQ(model->input("inputs_embeds").get_partial_shape(), (ov::PartialShape{1, -1, hidden}));
}

// Gemma-3's VLM language model, as build_token_type_ids_test_model() makes it.
std::shared_ptr<ov::Model> make_pipeline_token_types_model() {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.sliding_window_size = 512;
    cfg.use_inputs_embeds = true;
    cfg.use_token_type_ids = true;
    return make_pipeline_pa_model(cfg);
}

// Gemma-3's VLM language model takes token types as [tokens, 1], or all
// dynamic. A variant takes them as [1, tokens], like its tokens, and its PA ops
// still take them token-first.
TEST(PAVariantModel, TakesTheTokenTypesSecondAndGivesThemToThePAOpsFirst) {
    constexpr int64_t tokens = 8;
    const auto cfg = ov::test::npuw::make_test_model_config();
    const auto hidden = static_cast<int64_t>(cfg.hidden_size);
    const auto pa_model = make_pipeline_token_types_model();
    std::size_t typed = 0;
    for (const auto& node : pa_model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(node) &&
            !ov::op::util::is_constant(node->get_input_node_ptr(ov::npuw::util::PAInput::TokenTypeIds))) {
            ++typed;
        }
    }
    ASSERT_GT(typed, 0u) << "SDPAToPagedAttention gives the PA ops no token types";

    const auto model = PACompiledModel::prepare_variant_model(pa_model);
    EXPECT_EQ(model->input("token_type_ids").get_partial_shape(), (ov::PartialShape{1, -1}));
    model->reshape({{"inputs_embeds", ov::PartialShape{1, tokens, hidden}},
                    {"position_ids", ov::PartialShape{1, tokens}},
                    {"token_type_ids", ov::PartialShape{1, tokens}}});
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            EXPECT_EQ(node->get_input_shape(ov::npuw::util::PAInput::TokenTypeIds).at(0), static_cast<std::size_t>(tokens));
        }
    }
}

// Cut at the pick of the sampled rows, the body returns the hidden states of
// all the tokens, and the LM head takes one sampled row and returns its
// logits, as the dynamic model does for each row.
TEST(PALMHeadModel, CutsTheModelAtThePickOfTheSampledRows) {
    const auto pa_model = make_pipeline_pa_model();
    auto logits = pa_model->output("logits").get_partial_shape();
    const auto hidden =
        pa_model->input("sampled_tokens_indices").get_target_inputs().begin()->get_node()->get_input_partial_shape(0);
    const auto parts = PACompiledModel::split_lm_head(pa_model);

    ASSERT_EQ(parts.lm_head->inputs().size(), 1u);
    const auto& row = parts.lm_head->input(0).get_partial_shape();
    ASSERT_TRUE(row.is_static());
    ASSERT_EQ(row.size(), 3u);
    EXPECT_EQ(row[0], 1);
    EXPECT_EQ(row[1], 1);
    logits[0] = 1;
    EXPECT_EQ(parts.lm_head->output(0).get_partial_shape(), logits);
    for (const auto& node : parts.lm_head->get_ordered_ops()) {
        EXPECT_FALSE(ov::is_type<ov::op::PagedAttentionExtension>(node)) << node;
    }

    ASSERT_EQ(parts.body->outputs().size(), 1u);
    EXPECT_EQ(parts.body->output(0).get_partial_shape(), hidden);
    EXPECT_FALSE(ov::npuw::util::has_input(parts.body, "sampled_tokens_indices"));
}

// With tied embeddings the embedding and the LM head read one table. The LM
// head shares no node with the body all the same.
TEST(PALMHeadModel, SharesNoNodeWithTheBodyWithTiedEmbeddings) {
    const auto pa_model = make_pipeline_pa_model();
    std::shared_ptr<ov::Node> lm_head = pa_model->output("logits").get_node()->input_value(0).get_node_shared_ptr();
    while (!ov::is_type<ov::op::v0::MatMul>(lm_head)) {
        lm_head = lm_head->input_value(0).get_node_shared_ptr();
    }
    std::shared_ptr<ov::Node> embedding;
    for (const auto& node : pa_model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v8::Gather>(node) &&
            node->get_input_partial_shape(0) == lm_head->get_input_partial_shape(1) &&
            node->get_input_element_type(0) == lm_head->get_input_element_type(1)) {
            embedding = node;
            break;
        }
    }
    ASSERT_NE(embedding, nullptr);
    lm_head->input(1).replace_source_output(embedding->input_value(0));
    pa_model->validate_nodes_and_infer_types();

    const auto parts = PACompiledModel::split_lm_head(pa_model);
    std::unordered_set<const ov::Node*> head;
    for (const auto& node : parts.lm_head->get_ordered_ops()) {
        head.insert(node.get());
    }
    for (const auto& node : parts.lm_head->get_ordered_ops()) {
        for (const auto& output : node->outputs()) {
            for (const auto& reader : output.get_target_inputs()) {
                EXPECT_TRUE(head.count(reader.get_node()) > 0) << node << " is read by " << *reader.get_node();
            }
        }
    }
}

// NPUW does not fold the layers between two PA ops with a Constant shared
// between them, so the Transposes on the two sides of a PA op do not share
// their order.
TEST(PAVariantModel, GivesTheTransposesAroundAPAOpTheirOwnOrders) {
    const auto model = PACompiledModel::prepare_variant_model(make_pipeline_pa_model());

    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        // The Transposes before the PA op and the one after its Reshape.
        std::vector<ov::Node*> transposes = {node->get_input_node_ptr(0)->get_input_node_ptr(0)->get_input_node_ptr(0)};
        for (const auto& reader : node->output(0).get_target_inputs()) {
            transposes.push_back(reader.get_node()->output(0).get_target_inputs().begin()->get_node());
        }
        for (const auto* transpose : transposes) {
            ASSERT_TRUE(ov::is_type<ov::op::v1::Transpose>(transpose)) << transpose->get_friendly_name();
        }
        EXPECT_NE(transposes.front()->get_input_node_ptr(1), transposes.back()->get_input_node_ptr(1));
    }
}

// A model whose PA ops are read otherwise is not one the variants can be made from.
TEST(PAVariantModel, RefusesAModelWithOtherPAReaders) {
    const auto pa_model = make_pipeline_pa_model();
    for (const auto& node : pa_model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            const auto readers = node->output(0).get_target_inputs();
            const auto relu = std::make_shared<ov::op::v0::Relu>(node->output(0));
            for (auto reader : readers) {
                reader.replace_source_output(relu);
            }
            break;
        }
    }
    EXPECT_THROW(PACompiledModel::prepare_variant_model(pa_model), ov::Exception);
}

// Nor is a model whose tokens are not in the batch position, [tokens, 1].
TEST(PAVariantModel, RefusesTokensUnsqueezedFirst) {
    const auto pa_model = make_pipeline_pa_model();
    for (const auto& unsqueeze : pa_model->input("input_ids").get_target_inputs()) {
        unsqueeze.get_node()->input(1).replace_source_output(ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
        unsqueeze.get_node()->validate_and_infer_types();
    }
    EXPECT_THROW(PACompiledModel::prepare_variant_model(pa_model), ov::Exception);
}

// The variants share one weights bank, which identifies a weight by the memory
// of its Constant. bf16 weights are converted before the variants are cloned,
// so that every variant has the same Constant and not a conversion of its own.
TEST(PAVariantModel, ConvertsBF16WeightsOnce) {
    const auto pa_model = make_pipeline_pa_model();
    for (const auto& node : pa_model->get_ordered_ops()) {
        if (ov::is_type<ov::op::v0::MatMul>(node) && ov::op::util::is_constant(node->get_input_node_ptr(1))) {
            const auto& shape = node->get_input_shape(1);
            auto weights =
                ov::op::v0::Constant::create(ov::element::bf16, shape, std::vector<float>(ov::shape_size(shape), 0.5f));
            node->input(1).replace_source_output(std::make_shared<ov::op::v0::Convert>(weights, ov::element::f32));
            break;
        }
    }
    const auto model = PACompiledModel::prepare_variant_model(pa_model);

    for (const auto& node : model->get_ordered_ops()) {
        EXPECT_NE(node->get_output_element_type(0), ov::element::bf16) << node->get_friendly_name();
    }
}

// How a request is fed beyond what the CB pipeline does.
struct Feed {
    bool bound_logits = false;  // the logits go into a tensor the caller set
    int32_t blocks_short = 0;   // the block tables are that many blocks short
};

// Runs a prefill of `prompt` tokens and one decode step for a batch of
// `sequences`, and returns the logits of each, as the CB pipeline would drive
// the model. With `embeds_width`, the tokens go in as embeddings of that width.
std::vector<std::vector<float>> prefill_and_decode(ov::CompiledModel& compiled,
                                                   std::size_t prompt,
                                                   std::size_t sequences,
                                                   std::size_t embeds_width = 0,
                                                   const Feed& feed = {}) {
    constexpr std::size_t kBlockSize = 32;
    constexpr std::size_t kBlocks = 8;
    auto request = compiled.create_infer_request();
    for (const auto& port : compiled.inputs()) {
        const auto& name = port.get_any_name();
        if (name.rfind("key_cache.", 0) == 0 || name.rfind("value_cache.", 0) == 0) {
            auto shape = port.get_partial_shape();
            shape[0] = static_cast<int64_t>(kBlocks * sequences);
            ov::Tensor cache(port.get_element_type(), shape.to_shape());
            std::fill_n(static_cast<uint8_t*>(cache.data()), cache.get_byte_size(), uint8_t{0});
            request.set_tensor(name, cache);
        }
    }
    const auto i32 = [](std::vector<int32_t> v) {
        ov::Tensor t(ov::element::i32, {v.size()});
        std::copy(v.begin(), v.end(), t.data<int32_t>());
        return t;
    };
    const auto i64 = [](std::vector<int64_t> v) {
        ov::Tensor t(ov::element::i64, {v.size()});
        std::copy(v.begin(), v.end(), t.data<int64_t>());
        return t;
    };
    std::vector<std::vector<float>> logits;
    std::size_t past = 0;
    for (const std::size_t tokens : {prompt, std::size_t{1}}) {
        const auto blocks = static_cast<int32_t>((past + tokens + kBlockSize - 1) / kBlockSize) - feed.blocks_short;
        std::vector<int64_t> ids, positions, sampled;
        std::vector<int32_t> subsequence_begins = {0}, table, table_begins = {0};
        for (std::size_t s = 0; s < sequences; ++s) {
            for (std::size_t i = 0; i < tokens; ++i) {
                ids.push_back(static_cast<int64_t>(1 + (past + i + s) * 7 % 250));
                positions.push_back(static_cast<int64_t>(past + i));
            }
            for (int32_t b = 0; b < blocks; ++b) {
                table.push_back(static_cast<int32_t>(s * kBlocks) + b);
            }
            sampled.push_back(static_cast<int64_t>(ids.size() - 1));
            subsequence_begins.push_back(static_cast<int32_t>(ids.size()));
            table_begins.push_back(static_cast<int32_t>(table.size()));
        }
        if (embeds_width > 0) {
            // Small embeddings, so that the output depends on every layer, not on the embeddings alone.
            ov::Tensor embeds(ov::element::f32, {ids.size(), embeds_width});
            for (std::size_t i = 0; i < ids.size(); ++i) {
                for (std::size_t j = 0; j < embeds_width; ++j) {
                    embeds.data<float>()[i * embeds_width + j] = 0.05f * std::sin(0.37f * ids[i] + 0.11f * j);
                }
            }
            request.set_tensor("inputs_embeds", embeds);
        } else {
            request.set_tensor("input_ids", i64(ids));
        }
        request.set_tensor("position_ids", i64(positions));
        request.set_tensor("past_lens", i32(std::vector<int32_t>(sequences, static_cast<int32_t>(past))));
        request.set_tensor("subsequence_begins", i32(subsequence_begins));
        request.set_tensor("block_indices", i32(table));
        request.set_tensor("block_indices_begins", i32(table_begins));
        ov::Tensor max_context_len(ov::element::i32, {});
        *max_context_len.data<int32_t>() = static_cast<int32_t>(past + tokens);
        request.set_tensor("max_context_len", max_context_len);
        request.set_tensor("sampled_tokens_indices", i64(sampled));
        ov::Tensor bound;
        if (feed.bound_logits) {
            const auto vocab = static_cast<std::size_t>(compiled.output("logits").get_partial_shape()[2].get_length());
            bound = ov::Tensor(ov::element::f32, {sampled.size(), 1, vocab});
            std::fill_n(bound.data<float>(), bound.get_size(), std::numeric_limits<float>::quiet_NaN());
            request.set_tensor("logits", bound);
        }
        request.infer();
        const auto out = feed.bound_logits ? bound : request.get_tensor("logits");
        logits.emplace_back(out.data<float>(), out.data<float>() + out.get_size());
        past += tokens;
    }
    return logits;
}

// Each prefill runs on the 128-token variant and twice on the 1-token one,
// the decode batch of 13 on the 8-, 4- and 1-token variants, all through NPUW
// on CPU, and the LM head once for each sampled row.
TEST(PACompiledModelEndToEnd, VariantsCompileAndMatchTheDynamicModel) {
    const auto model = make_pipeline_pa_model();
    // The model meets the chunkable contract, so the variants serve it.
    const std::set<std::string> controls = {"input_ids",
                                            "position_ids",
                                            "past_lens",
                                            "subsequence_begins",
                                            "block_indices",
                                            "block_indices_begins",
                                            "max_context_len",
                                            "sampled_tokens_indices"};
    for (const auto& input : model->inputs()) {
        const auto& name = input.get_any_name();
        const bool cache = name.rfind("key_cache.", 0) == 0 || name.rfind("value_cache.", 0) == 0;
        ASSERT_TRUE(cache || controls.count(name) > 0) << "unexpected input " << name;
    }
    ASSERT_EQ(model->input("input_ids").get_partial_shape().rank().get_length(), 1);
    ASSERT_EQ(model->input("position_ids").get_partial_shape().rank().get_length(), 1);

    // The cache precision comes with the model, in its runtime options, so the
    // PA blocks of the variants must take it from the dynamic model.
    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    const ov::AnyMap common = {{ov::hint::inference_precision.name(), ov::element::f32}};
    ov::AnyMap npuw = common;
    npuw.insert({{"NPU_USE_NPUW", "YES"}, {"NPUW_PA", "YES"}, {"NPUW_DEVICES", "CPU"}, {"NPUW_F16IC", "NO"}});
    // A device id names an NPU. The CPU running the PA blocks takes none.
    npuw.insert({ov::device::id.name(), "0"});

    ov::Core core;
    auto reference = core.compile_model(model->clone(), "CPU", common);
    ov::CompiledModel front_end;
    ASSERT_NO_THROW(front_end = core.compile_model(model->clone(), "NPU", npuw));

    const auto expected = prefill_and_decode(reference, 130, 13);
    const auto actual = prefill_and_decode(front_end, 130, 13);
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t step = 0; step < expected.size(); ++step) {
        ASSERT_EQ(expected[step].size(), actual[step].size());
        float scale = 1.f;
        for (const auto v : expected[step]) {
            scale = std::max(scale, std::fabs(v));
        }
        for (std::size_t i = 0; i < expected[step].size(); ++i) {
            EXPECT_NEAR(expected[step][i], actual[step][i], 1e-3f * scale) << "step " << step << " at " << i;
        }
    }
}

// A VLM takes its tokens as embeddings. The variants take their rows as they
// take ids, as [1, tokens, hidden], and serve the dispatches the same way.
TEST(PACompiledModelEndToEnd, VariantsTakeEmbeddingsAndMatchTheDynamicModel) {
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.use_inputs_embeds = true;
    const auto model = make_pipeline_pa_model(cfg);
    ASSERT_FALSE(ov::npuw::util::has_input(model, "input_ids"));
    ASSERT_EQ(model->input("inputs_embeds").get_partial_shape().rank().get_length(), 2);
    const auto variant = PACompiledModel::prepare_variant_model(model);
    ASSERT_NE(variant, nullptr);
    EXPECT_EQ(variant->input("inputs_embeds").get_partial_shape(),
              (ov::PartialShape{1, -1, static_cast<int64_t>(cfg.hidden_size)}));

    model->set_rt_info("f16", "runtime_options", ov::hint::kv_cache_precision.name());
    const ov::AnyMap common = {{ov::hint::inference_precision.name(), ov::element::f32}};
    ov::AnyMap npuw = common;
    npuw.insert({{"NPU_USE_NPUW", "YES"}, {"NPUW_PA", "YES"}, {"NPUW_DEVICES", "CPU"}, {"NPUW_F16IC", "NO"}});

    ov::Core core;
    auto reference = core.compile_model(model->clone(), "CPU", common);
    ov::CompiledModel front_end;
    ASSERT_NO_THROW(front_end = core.compile_model(model->clone(), "NPU", npuw));

    const auto expected = prefill_and_decode(reference, 130, 13, cfg.hidden_size);
    const auto actual = prefill_and_decode(front_end, 130, 13, cfg.hidden_size);
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t step = 0; step < expected.size(); ++step) {
        ASSERT_EQ(expected[step].size(), actual[step].size());
        float scale = 1.f;
        for (const auto v : expected[step]) {
            scale = std::max(scale, std::fabs(v));
        }
        for (std::size_t i = 0; i < expected[step].size(); ++i) {
            EXPECT_NEAR(expected[step][i], actual[step][i], 1e-3f * scale) << "step " << step << " at " << i;
        }
    }
}

// The variants on CPU, as the tests below compile them.
ov::CompiledModel compile_front_end(ov::Core& core, const std::shared_ptr<ov::Model>& model) {
    return core.compile_model(model->clone(),
                              "NPU",
                              {{ov::hint::inference_precision.name(), ov::element::f32},
                               {"NPU_USE_NPUW", "YES"},
                               {"NPUW_PA", "YES"},
                               {"NPUW_DEVICES", "CPU"},
                               {"NPUW_F16IC", "NO"}});
}

void expect_close(const std::vector<std::vector<float>>& expected, const std::vector<std::vector<float>>& actual) {
    ASSERT_EQ(expected.size(), actual.size());
    for (std::size_t step = 0; step < expected.size(); ++step) {
        ASSERT_EQ(expected[step].size(), actual[step].size());
        float scale = 1.f;
        for (const auto v : expected[step]) {
            scale = std::max(scale, std::fabs(v));
        }
        for (std::size_t i = 0; i < expected[step].size(); ++i) {
            EXPECT_NEAR(expected[step][i], actual[step][i], 1e-3f * scale) << "step " << step << " at " << i;
        }
    }
}

// The logits go into the caller's tensor when it set one, as the dynamic model's would.
TEST(PACompiledModelEndToEnd, VariantsWriteTheLogitsIntoTheCallersTensor) {
    const auto model = make_pipeline_pa_model();
    ov::Core core;
    auto reference =
        core.compile_model(model->clone(), "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}});
    auto front_end = compile_front_end(core, model);
    Feed feed;
    feed.bound_logits = true;
    expect_close(prefill_and_decode(reference, 130, 13), prefill_and_decode(front_end, 130, 13, 0, feed));
}

// Gemma-3 computes the sliding window of its local layers from Constants and
// gives its global layers a Constant 0. The variants still fold the layers and
// match the dynamic model.
TEST(PACompiledModelEndToEnd, VariantsServeLayersWithComputedAndConstantWindows) {
    constexpr std::size_t kSlidingWindow = ov::npuw::util::PAInput::Scale + 1;
    auto cfg = ov::test::npuw::make_test_model_config();
    cfg.num_layers = 4;
    const auto model = make_pipeline_pa_model(cfg);
    std::size_t layer = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (!ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            continue;
        }
        std::shared_ptr<ov::Node> window = ov::op::v0::Constant::create(ov::element::i32, {}, {0});
        if (layer++ != 3) {
            const auto half = std::make_shared<ov::op::v0::Convert>(
                ov::op::v0::Constant::create(ov::element::i64, {}, {4}),
                ov::element::i32);
            window = std::make_shared<ov::op::v1::Multiply>(half, ov::op::v0::Constant::create(ov::element::i32, {}, {2}));
        }
        node->input(kSlidingWindow).replace_source_output(window);
    }
    ASSERT_EQ(layer, 4u);
    model->validate_nodes_and_infer_types();
    ov::Core core;
    auto reference =
        core.compile_model(model->clone(), "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}});
    auto front_end = compile_front_end(core, model);
    expect_close(prefill_and_decode(reference, 130, 13), prefill_and_decode(front_end, 130, 13));
}

// A block table that does not cover its context is rejected before it reaches
// the PA device, by the device's block size.
TEST(PACompiledModelEndToEnd, RejectsABlockTableShortOfTheContext) {
    const auto model = make_pipeline_pa_model();
    ov::Core core;
    auto front_end = compile_front_end(core, model);
    Feed feed;
    feed.blocks_short = 1;
    EXPECT_THROW(prefill_and_decode(front_end, 130, 1, 0, feed), ov::Exception);
}

// Sets an environment variable for one test and restores the previous value.
class ScopedEnv final {
public:
    ScopedEnv(const char* name, const char* value) : m_name(name) {
        if (const char* old = std::getenv(name)) {
            m_old = old;
        }
        set(value);
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
    ~ScopedEnv() {
        set(m_old ? m_old->c_str() : nullptr);
    }

private:
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(m_name.c_str(), value ? value : "");
#else
        value ? setenv(m_name.c_str(), value, 1) : unsetenv(m_name.c_str());
#endif
    }
    std::string m_name;
    std::optional<std::string> m_old;
};

TEST(PACompiledModelEndToEnd, RejectsAPADeviceOtherThanCPUGPUOrNPU) {
    const ScopedEnv env("OPENVINO_NPUW_PA_DEVICE", "TEMPLATE");
    const ov::AnyMap npuw = {{"NPU_USE_NPUW", "YES"}, {"NPUW_PA", "YES"}, {"NPUW_DEVICES", "CPU"}};
    ov::Core core;
    OV_EXPECT_THROW(core.compile_model(make_pipeline_pa_model(), "NPU", npuw),
                    ov::Exception,
                    testing::HasSubstr("CPU, a GPU or NPU"));
}

// Compiles the model with its PA ops on NPU, offline: the PA blocks through the
// plugin's compiler, without a device. E#244289: the prebuilt compiler in
// download_compiler_libs.cmake has no PagedAttention support, so the tests that
// compile this way stay disabled until that pin moves past it.
ov::CompiledModel compile_with_pa_on_npu(const std::shared_ptr<ov::Model>& model, ov::AnyMap npuw = {}) {
    const ScopedEnv env("OPENVINO_NPUW_PA_DEVICE", "NPU");
    ov::Core core;
    core.set_property("NPU", {{ov::intel_npu::platform.name(), ov::intel_npu::Platform::NPU5010}});
    npuw.insert({{"NPU_USE_NPUW", "YES"}, {"NPUW_PA", "YES"}});
    return core.compile_model(model, "NPU", npuw);
}

// The variants and their PA blocks on NPU, no 1:1 model. The caller's caches
// take the NPU layout, and the block size is the one the compiled PA blocks
// publish.
TEST(PACompiledModelEndToEnd, DISABLED_RunsThePAOpsOnNPU) {
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = compile_with_pa_on_npu(make_pipeline_pa_model()));

    EXPECT_EQ(compiled.get_property(ov::execution_devices), std::vector<std::string>{"NPU"});
    const auto runtime_model = compiled.get_runtime_model();
    ASSERT_TRUE(runtime_model->has_rt_info(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE));
    EXPECT_EQ(runtime_model->get_rt_info<std::size_t>(ov::exec_model_info::PAGED_ATTENTION_BLOCK_SIZE), 64u);
    const auto key_cache = compiled.input("key_cache.0");
    const auto value_cache = compiled.input("value_cache.0");
    EXPECT_EQ(key_cache.get_element_type(), ov::element::f16);
    EXPECT_EQ(value_cache.get_element_type(), ov::element::f16);
    EXPECT_EQ(key_cache.get_partial_shape()[2], 64);
    EXPECT_EQ(value_cache.get_partial_shape()[3], 64);
    EXPECT_NO_THROW(compiled.output("logits"));
}

// With f32 links the PA blocks get f32 queries, keys and values. The NPU PA
// block still takes them in f16.
TEST(PACompiledModelEndToEnd, DISABLED_RunsThePAOpsOnNPUWithF32Links) {
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = compile_with_pa_on_npu(make_pipeline_pa_model(), {{"NPUW_F16IC", "NO"}}));
    EXPECT_EQ(compiled.get_property(ov::execution_devices), std::vector<std::string>{"NPU"});
    EXPECT_NO_THROW(compiled.output("logits"));
}

// Layers with different sliding windows, as Gemma-3's local and global ones:
// the folded PA block on NPU takes the window at run time, so the variants
// still serve the model.
TEST(PACompiledModelEndToEnd, DISABLED_RunsThePAOpsOfLayersWithDifferentWindowsOnNPU) {
    constexpr std::size_t kSlidingWindow = ov::npuw::util::PAInput::Scale + 1;
    const auto model = make_pipeline_pa_model();
    for (const auto& node : model->get_ordered_ops()) {
        if (ov::is_type<ov::op::PagedAttentionExtension>(node)) {
            node->input(kSlidingWindow).replace_source_output(ov::op::v0::Constant::create(ov::element::i32, {}, {16}));
            break;
        }
    }
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = compile_with_pa_on_npu(model));
    EXPECT_EQ(compiled.get_property(ov::execution_devices), std::vector<std::string>{"NPU"});
    EXPECT_NO_THROW(compiled.output("logits"));
}

// Gemma-3's VLM language model, token types included, runs on NPU in the
// variants only.
TEST(PACompiledModelEndToEnd, DISABLED_RunsThePAOpsOfAVLMWithTokenTypesOnNPU) {
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled =
                        compile_with_pa_on_npu(make_pipeline_token_types_model()));
    EXPECT_EQ(compiled.get_property(ov::execution_devices), std::vector<std::string>{"NPU"});
    EXPECT_NO_THROW(compiled.input("token_type_ids"));
    EXPECT_NO_THROW(compiled.input("inputs_embeds"));
}

// A model outside the contract of the variants has nothing to run on NPU.
TEST(PACompiledModelEndToEnd, RefusesAModelOutsideTheVariantsWithThePAOpsOnNPU) {
    const auto model = make_pipeline_pa_model();
    auto extra = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    extra->output(0).get_tensor().set_names({"rope_deltas"});
    model->add_parameters({extra});
    OV_EXPECT_THROW(compile_with_pa_on_npu(model),
                    ov::Exception,
                    testing::HasSubstr("input 'rope_deltas' is not one the variants take"));
}

}  // namespace
