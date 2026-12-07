// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Tests for ov::frontend::gguf::pass::AdaptToGenAI, which rewrites a stateful gguf-IO model
// (inp_tokens/inp_pos/self_kq_mask/token_len_per_seq [+ inp_out_ids, beam_idx]) into genai's
// input_ids/attention_mask/position_ids/beam_idx contract.
//
// These models are built by hand (not via SingleOpBuilder/FrontEnd::convert): AdaptToGenAI needs
// several gguf inputs present together, which no single ggml op translation produces, and the two
// fixes below specifically need the exact node shapes translate_get_rows itself builds.

#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <sstream>

#include "common_test_utils/node_builders/constant.hpp"
#include "gtest/gtest.h"
#include "model_contract.hpp"
#include "node_context.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/validation_util.hpp"
#include "openvino/core/visibility.hpp"
#include "openvino/frontend/gguf/adapt_to_genai.hpp"
#include "openvino/frontend/gguf/extension/genai.hpp"
#include "openvino/frontend/gguf/frontend.hpp"
#include "openvino/frontend/gguf/make_stateful.hpp"
#include "openvino/frontend/gguf/tokenizer_metadata.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_attention.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/sink.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/tanh.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/util/variable.hpp"
#include "openvino/pass/constant_folding.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/pass/sdpa_to_paged_attention.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "quant/weights.hpp"
#include "transformations/common_optimizations/compress_float_constants.hpp"
#include "utils.hpp"

using namespace ov_gguf_test;
using namespace ov::op;
using ov::frontend::gguf::pass::AdaptToGenAI;

namespace {

// A minimal gguf-IO model: the four Parameters AdaptToGenAI requires, a token-embedding lookup
// built exactly the way translate_get_rows builds it (Squeeze -> Gather -> Unsqueeze, friendly
// name ending "_embd"), and a trivial rank-4 logits Result depending on it. `vocab`/`hidden` size
// the embedding table; `embd` returns the Unsqueeze so tests can inspect/replace it.
//
// If `with_inp_out_ids` is set, also adds an inp_out_ids Parameter and a row-selection subgraph
// on top of embd, built exactly the way translate_get_rows's rank-4/dim1==1 branch builds it
// (Squeeze(embd,[0,1]) -> Gather(., Squeeze(inp_out_ids,[0,1]), axis=0) -> Unsqueeze(axis=0)) --
// the same shape "attn_out_g"/"inpSA_g" have in a real model.
struct MinimalGgufModel {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<v0::Parameter> inp_tokens;
    std::shared_ptr<ov::Node> embd;  // Unsqueeze(Gather(vocab, Squeeze(inp_tokens)), axis=0)
    std::shared_ptr<v0::Parameter> inp_out_ids;
    std::shared_ptr<ov::Node> row_select;  // Unsqueeze(Gather(Squeeze(embd), Squeeze(inp_out_ids)), axis=0)
    // A second, independent embedding-table lookup keyed on the same inp_tokens indices, mirroring
    // Gemma4's per-layer "pe_tok_flat" (GET_ROWS(per_layer_token_embd.weight, inp_tokens)):
    // Unsqueeze(Gather(pe_table, Squeeze(inp_tokens)), axis=0). Its friendly name deliberately does
    // NOT end in "_embd" -- FixEmbdAxis must find it structurally (rooted at inp_tokens), not by name.
    std::shared_ptr<ov::Node> pe_tok;
};

void add_probe_result(const std::shared_ptr<ov::Model>& model,
                      const ov::Output<ov::Node>& value,
                      const std::string& name) {
    auto result = std::make_shared<v0::Result>(value);
    result->set_friendly_name(name);
    model->add_results({result});
}

void name_probe_outputs(const std::shared_ptr<ov::Model>& model) {
    for (const auto& result : model->get_results()) {
        const auto& name = result->get_friendly_name();
        if (name.rfind("test_probe_", 0) == 0)
            result->input_value(0).set_names({name});
    }
}

std::map<std::string, ov::Tensor> make_genai_inputs(size_t length, size_t past = 0) {
    ov::Tensor ids(ov::element::i64, {1, length}), mask(ov::element::i64, {1, past + length});
    ov::Tensor positions(ov::element::i64, {1, length}), beam(ov::element::i32, {1});
    for (size_t i = 0; i < length; ++i) {
        ids.data<int64_t>()[i] = int64_t(i);
        positions.data<int64_t>()[i] = int64_t(past + i);
    }
    std::fill_n(mask.data<int64_t>(), mask.get_size(), 1);
    beam.data<int32_t>()[0] = 0;
    return {{"input_ids", ids}, {"attention_mask", mask}, {"position_ids", positions}, {"beam_idx", beam}};
}

// Expect 0 where `allowed(q, k)` and a large negative bias elsewhere in a [queries, keys] mask.
void expect_mask(const float* mask,
                 size_t queries,
                 size_t keys,
                 const std::function<bool(size_t, size_t)>& allowed,
                 const std::function<bool(size_t)>& skip_query = {}) {
    for (size_t q = 0; q < queries; ++q) {
        if (skip_query && skip_query(q))
            continue;
        for (size_t k = 0; k < keys; ++k) {
            if (allowed(q, k))
                EXPECT_EQ(mask[q * keys + k], 0.f) << "q=" << q << " k=" << k;
            else
                EXPECT_LT(mask[q * keys + k], -1e4f) << "q=" << q << " k=" << k;
        }
    }
}

MinimalGgufModel build_minimal_gguf_model(int64_t vocab = 4,
                                          int64_t hidden = 2,
                                          bool with_inp_out_ids = false,
                                          bool with_second_inp_tokens_lookup = false) {
    MinimalGgufModel m;

    m.inp_tokens = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{1, 1, 1, -1}, "inp_tokens");
    auto inp_pos = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{1, 1, 1, -1}, "inp_pos");
    auto self_kq_mask = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask");
    auto token_len_per_seq = ov::test::utils::make_param(ov::element::i64, ov::PartialShape{1}, "token_len_per_seq");
    auto beam_idx = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{-1}, "beam_idx");

    std::vector<float> table_values(vocab * hidden);
    for (size_t i = 0; i < table_values.size(); ++i) {
        table_values[i] = static_cast<float>(i);
    }
    auto vocab_table = v0::Constant::create(ov::element::f32, {(size_t)vocab, (size_t)hidden}, table_values);

    auto squeeze_01 = v0::Constant::create(ov::element::i64, {2}, {0, 1});
    auto axis0 = v0::Constant::create(ov::element::i64, {1}, {0});

    // Mirrors translate_get_rows's embedding-table ("else", rank-2 data) branch exactly:
    // Squeeze(indices, [0,1]) -> Gather(table, ., axis=0) -> Unsqueeze(., axis=0).
    auto indices = std::make_shared<v0::Squeeze>(m.inp_tokens, squeeze_01);
    auto gather = std::make_shared<v8::Gather>(vocab_table, indices, axis0);
    m.embd = std::make_shared<v0::Unsqueeze>(gather, axis0);
    m.embd->set_friendly_name("Unsqueeze_test_embd");
    m.embd->get_rt_info()["gguf.token_embedding"] = true;

    ov::ParameterVector params{m.inp_tokens, inp_pos, self_kq_mask, token_len_per_seq, beam_idx};
    if (with_inp_out_ids) {
        m.inp_out_ids = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{1, 1, 1, -1}, "inp_out_ids");
        params.push_back(m.inp_out_ids);

        // Mirrors translate_get_rows's rank-4/dim1==1 branch ("attn_out_g"/"inpSA_g" in a real
        // model): Squeeze(data,[0,1]) -> Gather(., Squeeze(indices,[0,1]), axis=0) -> Unsqueeze(0).
        auto data_squeeze = std::make_shared<v0::Squeeze>(m.embd, squeeze_01);
        auto row_indices = std::make_shared<v0::Squeeze>(m.inp_out_ids, squeeze_01);
        auto row_gather = std::make_shared<v8::Gather>(data_squeeze, row_indices, axis0);
        m.row_select = std::make_shared<v0::Unsqueeze>(row_gather, axis0);
        m.row_select->set_friendly_name("Unsqueeze_test_row_select");
    }

    ov::ResultVector results;
    if (with_second_inp_tokens_lookup) {
        std::vector<float> pe_table_values(vocab * hidden);
        for (size_t i = 0; i < pe_table_values.size(); ++i) {
            pe_table_values[i] = static_cast<float>(1000 + i);
        }
        auto pe_table = v0::Constant::create(ov::element::f32, {(size_t)vocab, (size_t)hidden}, pe_table_values);
        auto pe_indices = std::make_shared<v0::Squeeze>(m.inp_tokens, squeeze_01);
        auto pe_gather = std::make_shared<v8::Gather>(pe_table, pe_indices, axis0);
        m.pe_tok = std::make_shared<v0::Unsqueeze>(pe_gather, axis0);
        m.pe_tok->set_friendly_name("Unsqueeze_test_pe_tok_flat");
        // Reachable from a Result: MatcherPass only visits nodes reachable from the model's
        // results/sinks, so an orphan branch would silently never be matched.
        results.push_back(std::make_shared<v0::Result>(m.pe_tok));
    }

    // A trivial rank-4 "logits" output so AdaptToGenAI's final logits reshape has something to
    // work on: reduce the hidden axis so the shape stays predictable regardless of vocab/hidden.
    auto logits_src = with_inp_out_ids ? m.row_select : m.embd;
    auto reduce_axis_3 = v0::Constant::create(ov::element::i64, {1}, {3});
    auto logits = std::make_shared<v1::ReduceSum>(logits_src, reduce_axis_3, true);
    results.insert(results.begin(), std::make_shared<v0::Result>(logits));

    m.model = std::make_shared<ov::Model>(results, params);
    return m;
}

}  // namespace

// AdaptToGenAI rewrites the gguf-style IO into genai's input_ids/attention_mask/position_ids
// contract, and beam_idx passes through unchanged (genai sets it directly).
TEST(GGUFAdaptToGenAI, RewritesIOContract) {
    auto m = build_minimal_gguf_model();

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));

    auto input_ids = find_parameter(m.model, "input_ids");
    auto attention_mask = find_parameter(m.model, "attention_mask");
    auto position_ids = find_parameter(m.model, "position_ids");
    auto beam_idx = find_parameter(m.model, "beam_idx");
    ASSERT_NE(input_ids, nullptr);
    ASSERT_NE(attention_mask, nullptr);
    ASSERT_NE(position_ids, nullptr);
    ASSERT_NE(beam_idx, nullptr);
    EXPECT_EQ(input_ids->get_element_type(), ov::element::i64);
    EXPECT_EQ(input_ids->get_partial_shape(), ov::PartialShape({-1, -1}));

    // logits reshaped to rank 3 [batch, seq, vocab].
    ASSERT_EQ(m.model->get_results().size(), 1);
    EXPECT_EQ(m.model->get_results()[0]->get_output_partial_shape(0).rank().get_length(), 3);
}

TEST(GGUFAdaptToGenAI, EmbeddingLookupRetainsBorrowedWeightParameter) {
    auto m = build_minimal_gguf_model();
    std::shared_ptr<v8::Gather> lookup;
    for (const auto& node : m.model->get_ops()) {
        if (auto gather = ov::as_type_ptr<v8::Gather>(node)) {
            if (ov::as_type_ptr<v0::Constant>(gather->get_input_node_shared_ptr(0))) {
                lookup = gather;
                break;
            }
        }
    }
    ASSERT_NE(lookup, nullptr);
    auto table = ov::test::utils::make_param(ov::element::f32, {4, 2}, "gguf.target_token_embedding");
    lookup->input(0).replace_source_output(table);
    m.model->add_parameters({table});
    AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(adapter.run_on_model(m.model));
    auto extracted = adapter.get_embedding_model();
    ASSERT_NE(extracted, nullptr);
    ASSERT_NO_THROW(extracted->validate_nodes_and_infer_types());
    EXPECT_NE(find_parameter(extracted, "gguf.target_token_embedding"), nullptr);
    ov::Core core;
    auto request = core.compile_model(extracted, "CPU").create_infer_request();
    ov::Tensor ids(ov::element::i64, {1, 2});
    ids.data<int64_t>()[0] = 1;
    ids.data<int64_t>()[1] = 3;
    request.set_tensor("input_ids", ids);
    request.set_tensor("gguf.target_token_embedding", make_f32_tensor({4, 2}, {0, 1, 2, 3, 4, 5, 6, 7}));
    request.infer();
    const auto result = request.get_tensor("inputs_embeds");
    ASSERT_EQ(result.get_shape(), (ov::Shape{1, 2, 2}));
    EXPECT_EQ(std::vector<float>(result.data<float>(), result.data<float>() + result.get_size()),
              (std::vector<float>{2, 3, 6, 7}));
}

TEST(GGUFAdaptToGenAI, AcceptsPrunedTokenCountInput) {
    auto m = build_minimal_gguf_model();
    auto count = find_parameter(m.model, "token_len_per_seq");
    ASSERT_NE(count, nullptr);
    ASSERT_TRUE(count->output(0).get_target_inputs().empty());
    m.model->remove_parameter(count);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    EXPECT_NE(find_parameter(m.model, "input_ids"), nullptr);
    EXPECT_NE(find_parameter(m.model, "attention_mask"), nullptr);
    EXPECT_NE(find_parameter(m.model, "position_ids"), nullptr);
    EXPECT_EQ(m.model->get_results().size(), 1);
    EXPECT_EQ(m.model->output().get_partial_shape().rank().get_length(), 3);
    EXPECT_FALSE(AdaptToGenAI().run_on_model(m.model));
}

// Without the required gguf inputs present, the pass is a no-op (e.g. a model already adapted, or
// not a gguf-IO model at all).
TEST(GGUFAdaptToGenAI, NoOpWithoutGgufInputs) {
    auto input_ids = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{-1, -1});
    auto result = std::make_shared<v0::Result>(input_ids);
    auto model = std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{input_ids});

    EXPECT_FALSE(AdaptToGenAI().run_on_model(model));
}

TEST(GGUFAdaptToGenAI, EmbeddingModeExtractsLookupAndAcceptsInjectedValues) {
    auto m = build_minimal_gguf_model();
    // Keep an unreachable consumer alive across adaptation. Rewiring inp_tokens also
    // updates this node, but it must not keep input_ids in the decoder's input contract.
    auto detached = std::make_shared<v0::Convert>(m.inp_tokens, ov::element::i64);
    AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(pass.run_on_model(m.model));
    ASSERT_NE(pass.get_embedding_model(), nullptr);
    EXPECT_EQ(find_parameter(m.model, "input_ids"), nullptr);
    ASSERT_NE(find_parameter(m.model, "inputs_embeds"), nullptr);
    EXPECT_NE(detached->input_value(0).get_node(), m.inp_tokens.get());
    for (size_t length : {1, 3}) {
        ov::Tensor ids(ov::element::i64, {1, length});
        for (size_t i = 0; i < length; ++i)
            ids.data<int64_t>()[i] = int64_t(i);
        ov::TensorVector lookup{ov::Tensor(ov::element::f32, {1, length, 2})};
        ASSERT_TRUE(pass.get_embedding_model()->evaluate(lookup, {ids}));
        for (size_t i = 0; i < 2 * length; ++i)
            EXPECT_EQ(lookup[0].data<float>()[i], float(i));
        ov::TensorVector inputs;
        for (const auto& p : m.model->get_parameters()) {
            if (p->get_friendly_name() == "inputs_embeds") {
                inputs.push_back(lookup[0]);
            } else {
                const auto shape = p->get_friendly_name() == "beam_idx" ? ov::Shape{1} : ov::Shape{1, length};
                inputs.emplace_back(p->get_element_type(), shape);
                std::memset(inputs.back().data(), 0, inputs.back().get_byte_size());
            }
        }
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, {1, length, 1})};
        ASSERT_TRUE(m.model->evaluate(outputs, inputs));
        ASSERT_EQ(outputs[0].get_shape(), (ov::Shape{1, length, 1}));
        for (size_t i = 0; i < length; ++i)
            EXPECT_EQ(outputs[0].data<float>()[i], float(4 * i + 1));
    }
    ov::Tensor batch_ids(ov::element::i64, {2, 1});
    batch_ids.data<int64_t>()[0] = 1;
    batch_ids.data<int64_t>()[1] = 3;
    ov::TensorVector batch_embeddings{ov::Tensor(ov::element::f32, {2, 1, 2})};
    ASSERT_TRUE(pass.get_embedding_model()->evaluate(batch_embeddings, {batch_ids}));
    EXPECT_EQ(batch_embeddings[0].get_shape(), (ov::Shape{2, 1, 2}));
    EXPECT_EQ(batch_embeddings[0].data<float>()[0], 2.f);
    EXPECT_EQ(batch_embeddings[0].data<float>()[2], 6.f);
    EXPECT_FALSE(pass.run_on_model(m.model));
}

TEST(GGUFAdaptToGenAI, DeepStackScattersMediaFeaturesAcrossBatchesAndAcceptsTextOnly) {
    auto m = build_minimal_gguf_model(4, 2);
    auto deepstack = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{-1, 2, -1, 2}, "deepstack_embeds");
    auto injection = std::make_shared<v1::ReduceSum>(deepstack, v0::Constant::create(ov::element::i64, {1}, {1}), true);
    auto combined = std::make_shared<v1::Add>(m.embd, injection);
    m.embd->output(0).replace(combined->output(0));
    combined->input(0).replace_source_output(m.embd);
    m.model->add_parameters({deepstack});
    AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(adapter.run_on_model(m.model));
    ov::Core core;
    auto request =
        core.compile_model(m.model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    for (size_t batch : {1, 2}) {
        for (size_t length : {3, 1, 2}) {
            ov::Tensor embeds(ov::element::f32, {batch, length, 2});
            std::fill_n(embeds.data<float>(), embeds.get_size(), 1.f);
            ov::Tensor positions(ov::element::i64, {batch, length});
            std::fill_n(positions.data<int64_t>(), positions.get_size(), 0);
            ov::Tensor attention(ov::element::i64, {batch, length});
            std::fill_n(attention.data<int64_t>(), attention.get_size(), 1);
            for (bool media : {true, false}) {
                for (bool packed : {false, true}) {
                    const ov::Shape token_shape = packed ? ov::Shape{batch * length, 1} : ov::Shape{batch, length};
                    embeds.set_shape({token_shape[0], token_shape[1], 2});
                    positions.set_shape(token_shape);
                    attention.set_shape(token_shape);
                    ov::Tensor mask(ov::element::boolean, {batch, media ? length : 1});
                    std::fill_n(mask.data<bool>(), mask.get_size(), false);
                    if (media)
                        for (size_t b = 0; b < batch; ++b)
                            mask.data<bool>()[b * length + length - 1] = true;
                    ov::Tensor features(ov::element::f32, {2, media ? batch : 1, 2});
                    for (size_t i = 0; i < features.get_size(); ++i)
                        features.data<float>()[i] = float(i + 1);
                    request.set_tensor("inputs_embeds", embeds);
                    request.set_tensor("position_ids", positions);
                    request.set_tensor("attention_mask", attention);
                    request.set_tensor("visual_pos_masks", mask);
                    request.set_tensor("deepstack_visual_embeds", features);
                    request.infer();
                    const auto output = request.get_output_tensor();
                    ASSERT_EQ(output.get_shape(), (ov::Shape{token_shape[0], token_shape[1], 1}));
                    for (size_t b = 0; b < batch; ++b)
                        for (size_t t = 0; t < length; ++t) {
                            float expected = 2.f;
                            if (media && t == length - 1)
                                for (size_t layer = 0; layer < 2; ++layer)
                                    for (size_t d = 0; d < 2; ++d)
                                        expected += features.data<float>()[(layer * batch + b) * 2 + d];
                            EXPECT_EQ(output.data<float>()[b * length + t], expected);
                        }
                }
            }
        }
    }
}

TEST(GGUFAdaptToGenAI, EmbeddingModeMovesPerLayerTokenLookupToItsOwnModel) {
    auto m = build_minimal_gguf_model(4, 2, false, true);
    m.pe_tok->get_rt_info()["gguf.per_layer_token_embedding"] = int64_t{2};
    AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(pass.run_on_model(m.model));
    EXPECT_EQ(find_parameter(m.model, "input_ids"), nullptr);
    EXPECT_NE(find_parameter(m.model, "inputs_embeds"), nullptr);
    EXPECT_EQ(m.model->input("per_layer_inputs").get_partial_shape(), (ov::PartialShape{-1, -1, 2, 1}));
    const auto& lookup = pass.get_embedding_model();
    ASSERT_EQ(lookup->outputs().size(), 1);
    EXPECT_EQ(lookup->output(0).get_any_name(), "inputs_embeds");
    const auto& per_layer = pass.get_per_layer_embedding_model();
    ASSERT_NE(per_layer, nullptr);
    EXPECT_EQ(per_layer->get_parameters().size(), 1);
    EXPECT_EQ(per_layer->input(0).get_any_name(), "input_ids");
    ASSERT_EQ(per_layer->outputs().size(), 1);
    EXPECT_EQ(per_layer->output(0).get_any_name(), "per_layer_inputs");
    EXPECT_EQ(per_layer->output(0).get_partial_shape(), (ov::PartialShape{-1, -1, 2, 1}));
}

TEST(GGUFAdaptToGenAI, MediaPaddingAcceptsIntegralMetadataAndRejectsInvalidValues) {
    const auto adapt = [](const ov::Any& padding) {
        auto m = build_minimal_gguf_model(8, 2, false, true);
        m.pe_tok->get_rt_info()["gguf.per_layer_token_embedding"] = int64_t{2};
        auto metadata = std::make_shared<ov::frontend::gguf::GGUFTokenizerMetadata>();
        metadata->config["tokens"] =
            std::vector<std::string>{"a", "b", "pad", "<|image|>", "<|video|>", "<|audio|>", "e", "f"};
        metadata->config["padding_token_id"] = padding;
        m.model->get_rt_info()[ov::frontend::gguf::gguf_tokenizer_metadata_key()] = metadata;
        AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
        pass.run_on_model(m.model);
        return pass.get_per_layer_embedding_model();
    };
    for (const auto& type : {ov::element::i8,
                             ov::element::u8,
                             ov::element::i16,
                             ov::element::u16,
                             ov::element::i32,
                             ov::element::u32,
                             ov::element::i64,
                             ov::element::u64}) {
        SCOPED_TRACE(type);
        const auto value = v0::Constant::create(type, {}, {2});
        auto lookup = adapt(value->get_tensor_view());
        ov::Tensor ids(ov::element::i64, {1, 4});
        std::iota(ids.data<int64_t>(), ids.data<int64_t>() + 4, 3);
        ov::TensorVector output{ov::Tensor(ov::element::f32, {1, 4, 2, 1})};
        ASSERT_TRUE(lookup->evaluate(output, {ids}));
        for (size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(output.front().data<float>()[2 * i], 1004.f);
            EXPECT_EQ(output.front().data<float>()[2 * i + 1], 1005.f);
        }
        EXPECT_EQ(output.front().data<float>()[6], 1012.f);
        EXPECT_EQ(output.front().data<float>()[7], 1013.f);
    }
    for (const auto& value : {v0::Constant::create(ov::element::i64, {0}, {}),
                              v0::Constant::create(ov::element::i64, {2}, {2, 2}),
                              v0::Constant::create(ov::element::f32, {}, {2}),
                              v0::Constant::create(ov::element::i64, {}, {-1}),
                              v0::Constant::create(ov::element::u64, {}, {uint64_t(-1)}),
                              v0::Constant::create(ov::element::i64, {}, {8})}) {
        EXPECT_THROW(adapt(value->get_tensor_view()), ov::Exception);
    }
    for (const auto& value : {ov::Any{}, ov::Any{std::string{"2"}}, ov::Any{int64_t{2}}}) {
        EXPECT_THROW(adapt(value), ov::Exception);
    }
}

TEST(GGUFAdaptToGenAI, MediaPaddingPreservesTokenIdsWithoutPaddingMetadata) {
    auto m = build_minimal_gguf_model(8, 2, false, true);
    m.pe_tok->get_rt_info()["gguf.per_layer_token_embedding"] = int64_t{2};
    auto metadata = std::make_shared<ov::frontend::gguf::GGUFTokenizerMetadata>();
    metadata->config["tokens"] =
        std::vector<std::string>{"a", "b", "c", "<|image|>", "<|video|>", "<|audio|>", "e", "f"};
    m.model->get_rt_info()[ov::frontend::gguf::gguf_tokenizer_metadata_key()] = metadata;
    AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(pass.run_on_model(m.model));
    ov::Tensor ids(ov::element::i64, {1, 4});
    std::iota(ids.data<int64_t>(), ids.data<int64_t>() + 4, 3);
    ov::TensorVector output{ov::Tensor(ov::element::f32, {1, 4, 2, 1})};
    ASSERT_TRUE(pass.get_per_layer_embedding_model()->evaluate(output, {ids}));
    for (size_t i = 0; i < output.front().get_size(); ++i)
        EXPECT_EQ(output.front().data<float>()[i], float(1006 + i));
}

// An untagged token lookup cannot be moved, so the language model keeps input_ids for it.
TEST(GGUFAdaptToGenAI, EmbeddingModePreservesUntaggedAuxiliaryTokenLookup) {
    auto m = build_minimal_gguf_model(4, 2, false, true);
    AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(pass.run_on_model(m.model));
    EXPECT_NE(find_parameter(m.model, "input_ids"), nullptr);
    EXPECT_NE(find_parameter(m.model, "inputs_embeds"), nullptr);
    EXPECT_EQ(pass.get_embedding_model()->get_parameters().size(), 1);
}

TEST(GGUFAdaptToGenAI, EmbeddingModeRetainsScalingOnce) {
    auto m = build_minimal_gguf_model();
    auto reduction = m.model->get_results().front()->input_value(0).get_node_shared_ptr();
    reduction->input(0).replace_source_output(
        std::make_shared<v1::Multiply>(m.embd, v0::Constant::create(ov::element::f32, {}, {7.f})));
    auto reference = m.model->clone();
    AdaptToGenAI().run_on_model(reference);
    AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    pass.run_on_model(m.model);
    auto inputs = make_genai_inputs(3);
    auto expected = run_on_cpu(reference, inputs);
    auto lookup = run_on_cpu(pass.get_embedding_model(), {{"input_ids", inputs.at("input_ids")}});
    inputs.erase("input_ids");
    inputs.emplace("inputs_embeds", lookup);
    auto actual = run_on_cpu(m.model, inputs);
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    for (size_t i = 0; i < actual.get_size(); ++i)
        EXPECT_FLOAT_EQ(actual.data<float>()[i], expected.data<float>()[i]);
}

TEST(GGUFAdaptToGenAI, BatchedMaskKeepsSequencesSeparateAndExcludesPadding) {
    auto m = build_minimal_gguf_model();
    auto mask = find_parameter(m.model, "self_kq_mask");
    add_probe_result(m.model, mask, "test_probe_global_mask");
    auto swa = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask_swa");
    m.model->add_parameters({swa});
    add_probe_result(m.model, swa, "test_probe_sliding_mask");
    m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_swa_window_key()] = int64_t{2};
    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    name_probe_outputs(m.model);
    ov::Core core;
    auto request = core.compile_model(m.model, "CPU").create_infer_request();
    // The second sequence has two left-padding columns and one current token. One-based
    // positions, as HF Gemma3 VLMs use, must produce the same masks.
    for (const auto& [origin, past] : std::vector<std::pair<int64_t, size_t>>{{0, 0}, {0, 2}, {1, 0}, {1, 2}}) {
        ov::Tensor ids(ov::element::i64, {2, 3}), positions(ov::element::i64, {2, 3});
        ov::Tensor attention(ov::element::i64, {2, past + 3}), beams(ov::element::i32, {2});
        std::fill_n(ids.data<int64_t>(), ids.get_size(), 1);
        std::fill_n(attention.data<int64_t>(), attention.get_size(), 1);
        attention.data<int64_t>()[past + 3] = attention.data<int64_t>()[past + 4] = 0;
        for (size_t i = 0; i < 3; ++i) {
            positions.data<int64_t>()[i] = origin + past + i;
            positions.data<int64_t>()[3 + i] = origin + std::max<int64_t>(0, int64_t(past + i) - 2);
        }
        beams.data<int32_t>()[0] = 0;
        beams.data<int32_t>()[1] = 1;
        request.set_tensor("input_ids", ids);
        request.set_tensor("attention_mask", attention);
        request.set_tensor("position_ids", positions);
        request.set_tensor("beam_idx", beams);
        request.infer();
        for (size_t layer = 0; layer < 2; ++layer) {
            const auto actual = request.get_tensor(layer == 0 ? "test_probe_global_mask" : "test_probe_sliding_mask");
            ASSERT_EQ(actual.get_shape(), (ov::Shape{2, 1, 3, past + 3}));
            for (size_t b = 0; b < 2; ++b) {
                // Padded query rows are ignored by generation.
                expect_mask(
                    actual.data<const float>() + b * 3 * (past + 3),
                    3,
                    past + 3,
                    [&](size_t q, size_t k) {
                        return k <= past + q && (b == 0 || k >= 2) && (layer == 0 || k + 2 > past + q);
                    },
                    [&](size_t q) {
                        return b == 1 && past + q < 2;
                    });
            }
        }
    }
}

using ImageAttentionMode = ov::frontend::gguf::ModelContract::ImageAttentionMode;

static void image_attention_contract(const std::shared_ptr<ov::Model>& model, ImageAttentionMode mode) {
    ov::frontend::gguf::ModelContract contract;
    contract.image_attention = mode;
    ov::frontend::gguf::write_model_contract(model, contract);
}

using GenAIContract = ov::frontend::gguf::ModelContract::GenAIContract;

TEST(GGUFAdaptToGenAI, TextPositionsRespectExplicitMultimodalLayout) {
    for (const auto layout :
         {GenAIContract::PositionLayout::THREE_AXIS, GenAIContract::PositionLayout::SEQUENCE_THREE_AXIS}) {
        auto m = build_minimal_gguf_model();
        m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_imrope_key()] = true;
        add_probe_result(m.model, find_parameter(m.model, "inp_pos"), "test_probe_positions");
        ov::frontend::gguf::ModelContract contract;
        contract.genai.emplace();
        contract.genai->position_layout = layout;
        ov::frontend::gguf::write_model_contract(m.model, contract);
        ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
        name_probe_outputs(m.model);
        auto inputs = make_genai_inputs(3);
        const std::vector<int64_t> positions{3, 7, 11};
        std::copy(positions.begin(), positions.end(), inputs.at("position_ids").data<int64_t>());
        auto request = ov::Core{}.compile_model(m.model, "CPU").create_infer_request();
        for (const auto& [name, value] : inputs)
            request.set_tensor(name, value);
        request.infer();
        const auto actual = request.get_tensor("test_probe_positions");
        ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 1, 1, 12}));
        const std::vector<int32_t> expected = layout == GenAIContract::PositionLayout::THREE_AXIS
                                                  ? std::vector<int32_t>{3, 7, 11, 3, 7, 11, 3, 7, 11, 0, 0, 0}
                                                  : std::vector<int32_t>{3, 7, 11, 3, 7, 11, 3, 7, 11, 3, 7, 11};
        EXPECT_EQ(std::vector<int32_t>(actual.data<int32_t>(), actual.data<int32_t>() + actual.get_size()), expected);
    }
}

TEST(GGUFAdaptToGenAI, RejectsNoncausalSlidingWindowBeforeRewriting) {
    auto m = build_minimal_gguf_model();
    auto swa = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask_swa");
    m.model->add_parameters({swa});
    m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_swa_window_key()] = int64_t{2};
    ov::frontend::gguf::ModelContract contract;
    contract.genai.emplace();
    contract.genai->causal_attention = false;
    ov::frontend::gguf::write_model_contract(m.model, contract);

    EXPECT_THROW(AdaptToGenAI().run_on_model(m.model), ov::Exception);
    EXPECT_NE(find_parameter(m.model, "inp_tokens"), nullptr);
    EXPECT_NE(find_parameter(m.model, "self_kq_mask_swa"), nullptr);
    EXPECT_EQ(find_parameter(m.model, "input_ids"), nullptr);
    EXPECT_NO_THROW(m.model->validate_nodes_and_infer_types());
}

TEST(GGUFAdaptToGenAI, ExplicitPositionLayoutSurvivesIRReloadAndArchitectureRename) {
    for (const auto layout :
         {GenAIContract::PositionLayout::THREE_AXIS, GenAIContract::PositionLayout::SEQUENCE_THREE_AXIS}) {
        for (const std::string architecture : {"unknown-decoder", "qwen3vl", "qwen35"}) {
            SCOPED_TRACE(architecture);
            auto m = build_minimal_gguf_model();
            m.embd->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0)->set_friendly_name("token_embd.weight");
            m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_imrope_key()] = true;
            m.model->get_rt_info()["gguf_architecture"] = "qwen3tts";
            add_probe_result(m.model, find_parameter(m.model, "inp_pos"), "test_probe_positions");
            ov::frontend::gguf::ModelContract contract;
            contract.genai.emplace();
            contract.genai->position_layout = layout;
            ov::frontend::gguf::write_model_contract(m.model, contract);
            auto restored = reload_ir_model(m.model);
            restored->get_rt_info()["gguf_architecture"] = architecture;
            ASSERT_TRUE(AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(restored));
            name_probe_outputs(restored);
            const bool three = layout == GenAIContract::PositionLayout::THREE_AXIS;
            EXPECT_EQ(restored->input("position_ids").get_partial_shape(), (ov::PartialShape{three ? 3 : 4, -1, -1}));
            auto inputs = make_genai_inputs(2);
            inputs.erase("input_ids");
            inputs["inputs_embeds"] = make_f32_tensor({1, 2, 2}, {0, 1, 2, 3});
            const std::vector<int64_t> positions =
                three ? std::vector<int64_t>{3, 7, 11, 2, 5, 13} : std::vector<int64_t>{3, 7, 11, 2, 5, 13, 17, 19};
            ov::Tensor coordinates(ov::element::i64, {three ? size_t{3} : size_t{4}, 1, 2});
            std::copy(positions.begin(), positions.end(), coordinates.data<int64_t>());
            inputs["position_ids"] = coordinates;
            auto request = ov::Core{}.compile_model(restored, "CPU").create_infer_request();
            for (const auto& [name, value] : inputs)
                request.set_tensor(name, value);
            request.infer();
            const auto actual = request.get_tensor("test_probe_positions");
            ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 1, 1, 8}));
            const std::vector<int32_t> expected = three ? std::vector<int32_t>{3, 7, 11, 2, 5, 13, 0, 0}
                                                        : std::vector<int32_t>{11, 2, 5, 13, 17, 19, 3, 7};
            EXPECT_EQ(std::vector<int32_t>(actual.data<int32_t>(), actual.data<int32_t>() + actual.get_size()),
                      expected);
            EXPECT_FALSE(AdaptToGenAI().run_on_model(restored));
        }
    }
}

TEST(GGUFAdaptToGenAI, ExplicitNamedOutputsAndBorrowedInputsSurviveIRReload) {
    for (const auto& [architecture, logits_first] : std::vector<std::pair<std::string, bool>>{{"unknown-draft", false},
                                                                                              {"unknown-draft", true},
                                                                                              {"eagle3", true},
                                                                                              {"qwen3tts", true}}) {
        SCOPED_TRACE(architecture + (logits_first ? " logits first" : " logits last"));
        auto m = build_minimal_gguf_model();
        auto table = ov::test::utils::make_param(ov::element::f32, {4, 2}, "external_table");
        m.embd->get_input_node_shared_ptr(0)->input(0).replace_source_output(table);
        m.embd->output(0).set_names({"opaque_features"});
        auto mapping = v0::Constant::create(ov::element::i64, {2}, {3, 7});
        mapping->output(0).set_names({"opaque_mapping"});
        m.model->add_parameters({table});
        m.model->add_results({std::make_shared<v0::Result>(m.embd), std::make_shared<v0::Result>(mapping)});
        m.model->get_rt_info()["gguf_architecture"] = "eagle3";
        ov::frontend::gguf::ModelContract contract;
        contract.genai.emplace();
        contract.genai->logits_first = logits_first;
        contract.genai->preserved_inputs = {"external_table"};
        contract.genai->auxiliary_outputs = {{"opaque_features", "last_hidden_state", 1},
                                             {"opaque_mapping", "token_mapping", std::nullopt}};
        ov::frontend::gguf::write_model_contract(m.model, contract);
        auto restored = reload_ir_model(m.model);
        restored->get_rt_info()["gguf_architecture"] = architecture;
        const auto decoded = ov::frontend::gguf::read_model_contract(restored);
        ASSERT_TRUE(decoded.genai);
        EXPECT_EQ(decoded.genai->logits_first, logits_first);
        ASSERT_EQ(decoded.genai->auxiliary_outputs.size(), 2);
        EXPECT_EQ(decoded.genai->auxiliary_outputs[0].source_tensor, "opaque_features");
        EXPECT_EQ(decoded.genai->auxiliary_outputs[0].squeeze_axis, std::optional<int64_t>{1});
        EXPECT_EQ(decoded.genai->preserved_inputs, (std::vector<std::string>{"external_table"}));
        ASSERT_TRUE(AdaptToGenAI().run_on_model(restored));
        EXPECT_EQ(restored->output(logits_first ? 0 : 2).get_any_name(), "logits");
        EXPECT_EQ(restored->output(logits_first ? 1 : 0).get_any_name(), "last_hidden_state");
        EXPECT_EQ(restored->output(logits_first ? 2 : 1).get_any_name(), "token_mapping");
        EXPECT_NE(find_parameter(restored, "external_table"), nullptr);
        auto inputs = make_genai_inputs(2);
        inputs["external_table"] = make_f32_tensor({4, 2}, {0, 1, 2, 3, 4, 5, 6, 7});
        auto compiled = ov::Core{}.compile_model(restored, "CPU", ov::hint::inference_precision(ov::element::f32));
        auto request = compiled.create_infer_request();
        for (const auto& [name, value] : inputs)
            request.set_tensor(name, value);
        request.infer();
        const auto hidden = request.get_tensor("last_hidden_state");
        ASSERT_EQ(hidden.get_shape(), (ov::Shape{1, 2, 2}));
        EXPECT_EQ(std::vector<float>(hidden.data<float>(), hidden.data<float>() + hidden.get_size()),
                  (std::vector<float>{0, 1, 2, 3}));
        const auto actual_mapping = request.get_tensor("token_mapping");
        EXPECT_EQ(std::vector<int64_t>(actual_mapping.data<int64_t>(),
                                       actual_mapping.data<int64_t>() + actual_mapping.get_size()),
                  (std::vector<int64_t>{3, 7}));
    }
}

TEST(GGUFAdaptToGenAI, PreservesInputByFriendlyNameWhenTensorAliasDiffers) {
    auto m = build_minimal_gguf_model();
    auto table = ov::test::utils::make_param(ov::element::f32, {4, 2}, "external_table_alias");
    table->set_friendly_name("external_table_friendly");
    table->output(0).set_names({"external_table_alias"});
    m.embd->get_input_node_shared_ptr(0)->input(0).replace_source_output(table);
    m.model->add_parameters({table});

    ov::frontend::gguf::ModelContract contract;
    contract.genai.emplace();
    contract.genai->preserved_inputs = {"external_table_friendly"};
    ov::frontend::gguf::write_model_contract(m.model, contract);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    EXPECT_NE(find_parameter(m.model, "external_table_friendly"), nullptr);
    EXPECT_NE(find_parameter(m.model, "external_table_alias"), nullptr);
    EXPECT_NO_THROW(m.model->validate_nodes_and_infer_types());
}

TEST(GGUFAdaptToGenAI, LegacyAuxiliaryOutputsAndBorrowedInputsSurviveIRReload) {
    for (const std::string architecture : {"eagle3", "qwen3tts"}) {
        for (const bool older_contract : {false, true}) {
            SCOPED_TRACE(architecture);
            auto m = build_minimal_gguf_model();
            auto table = ov::test::utils::make_param(ov::element::f32, {4, 2}, "gguf.target_token_embedding");
            m.embd->get_input_node_shared_ptr(0)->input(0).replace_source_output(table);
            m.embd->set_friendly_name(architecture == "eagle3" ? "eagle3.prenorm" : "qwen3tts.hidden_states");
            m.model->add_parameters({table});
            m.model->add_results({std::make_shared<v0::Result>(m.embd)});
            if (architecture == "eagle3") {
                auto mapping = v0::Constant::create(ov::element::i64, {2}, {3, 7});
                mapping->set_friendly_name("d2t");
                m.model->add_results({std::make_shared<v0::Result>(mapping)});
            }
            m.model->get_rt_info()["gguf_architecture"] = architecture;
            if (older_contract)
                ov::frontend::gguf::write_model_contract(m.model, {});
            auto restored = reload_ir_model(m.model);
            ASSERT_TRUE(AdaptToGenAI().run_on_model(restored));
            EXPECT_EQ(restored->output("last_hidden_state").get_partial_shape(), (ov::PartialShape{-1, -1, 2}));
            EXPECT_NE(find_parameter(restored, "gguf.target_token_embedding"), nullptr);
            auto compiled = ov::Core{}.compile_model(restored, "CPU", ov::hint::inference_precision(ov::element::f32));
            auto request = compiled.create_infer_request();
            auto inputs = make_genai_inputs(2);
            inputs["gguf.target_token_embedding"] = make_f32_tensor({4, 2}, {0, 1, 2, 3, 4, 5, 6, 7});
            for (const auto& [name, value] : inputs)
                request.set_tensor(name, value);
            request.infer();
            const auto hidden = request.get_tensor("last_hidden_state");
            EXPECT_EQ(std::vector<float>(hidden.data<float>(), hidden.data<float>() + hidden.get_size()),
                      (std::vector<float>{0, 1, 2, 3}));
            if (architecture == "eagle3") {
                EXPECT_EQ(restored->output(0).get_any_name(), "logits");
                const auto mapping = request.get_tensor("d2t");
                EXPECT_EQ(std::vector<int64_t>(mapping.data<int64_t>(), mapping.data<int64_t>() + mapping.get_size()),
                          (std::vector<int64_t>{3, 7}));
            }
        }
    }
}

TEST(GGUFAdaptToGenAI, ExplicitRoleOverridesArchitectureAndLegacyInputNames) {
    const std::vector<std::tuple<bool, std::optional<bool>, bool>> cases{{false, std::nullopt, false},
                                                                         {true, std::nullopt, true},
                                                                         {false, true, true},
                                                                         {true, false, false}};
    for (const auto& [nested, capability, enabled] : cases) {
        auto m = build_minimal_gguf_model();
        m.model->get_rt_info()["gguf_architecture"] = "dspark";
        m.model->add_parameters({ov::test::utils::make_param(ov::element::f32, {1, 1, 2, 3}, "dspark_ctx_feat")});
        ov::frontend::gguf::ModelContract contract;
        contract.genai.emplace();
        contract.genai->enabled = nested;
        contract.supports_genai_adaptation = capability;
        ov::frontend::gguf::write_model_contract(m.model, contract);
        m.model->set_rt_info(std::string(nested ? "true" : "false"), {"gguf_model_contract", "genai", "enabled"});
        if (!capability)
            m.model->get_rt_info()["gguf_model_contract"].as<ov::AnyMap>().erase("supports_genai_adaptation");
        auto restored = reload_ir_model(m.model);
        EXPECT_EQ(AdaptToGenAI().run_on_model(restored), enabled);
        EXPECT_EQ(find_parameter(restored, enabled ? "input_ids" : "inp_tokens") != nullptr, true);
    }
}

TEST(GGUFAdaptToGenAI, PrefixAttentionContractHandlesCachedAndPaddedKeysAfterIRReload) {
    for (const bool legacy : {false, true}) {
        SCOPED_TRACE(legacy);
        auto m = build_minimal_gguf_model();
        const std::string context_input = legacy ? "hidden_states" : "opaque_context";
        auto context = ov::test::utils::make_param(ov::element::f32, {1, 1, -1, 3}, context_input);
        m.model->add_parameters({context});
        add_probe_result(m.model, find_parameter(m.model, "self_kq_mask"), "test_probe_prefix_mask");
        add_probe_result(m.model, find_parameter(m.model, "token_len_per_seq"), "test_probe_prefix_count");
        m.model->get_rt_info()["gguf_architecture"] = legacy ? "dflash" : "unknown-prefix-decoder";
        ov::frontend::gguf::ModelContract contract;
        if (!legacy) {
            contract.genai.emplace();
            contract.genai->causal_attention = false;
            contract.genai->attention_context_input = context_input;
        }
        ov::frontend::gguf::write_model_contract(m.model, contract);
        auto restored = reload_ir_model(m.model);
        ASSERT_TRUE(AdaptToGenAI().run_on_model(restored));
        name_probe_outputs(restored);
        auto inputs = make_genai_inputs(3, 4);
        inputs["attention_mask"].data<int64_t>()[1] = 0;
        inputs["attention_mask"].data<int64_t>()[6] = 0;
        inputs["hidden_states"] = make_f32_tensor({1, 2, 3}, std::vector<float>(6, 0.f));
        auto compiled = ov::Core{}.compile_model(restored, "CPU", ov::hint::inference_precision(ov::element::f32));
        auto request = compiled.create_infer_request();
        for (const auto& [name, value] : inputs)
            request.set_tensor(name, value);
        request.infer();
        const auto mask = request.get_tensor("test_probe_prefix_mask");
        ASSERT_EQ(mask.get_shape(), (ov::Shape{1, 1, 5, 7}));
        expect_mask(mask.data<float>(), 5, 7, [](size_t, size_t key) {
            return key != 1 && key != 6;
        });
        EXPECT_EQ(request.get_tensor("test_probe_prefix_count").data<int64_t>()[0], 5);
    }
}

TEST(GGUFAdaptToGenAI, LegacyGenAIFieldsResolveWhenOnlyOlderContractFieldsExist) {
    for (const bool older_contract : {false, true}) {
        auto m = build_minimal_gguf_model();
        m.model->get_rt_info()["gguf_architecture"] = "qwen3tts";
        if (older_contract)
            m.model->get_rt_info()["gguf_model_contract"] =
                ov::AnyMap{{"image_attention", std::string{"causal"}}, {"batchable_recurrent", std::string{"auto"}}};
        const auto restored = reload_ir_model(m.model);
        const auto contract = ov::frontend::gguf::read_model_contract(restored);
        ASSERT_TRUE(contract.genai);
        EXPECT_EQ(contract.genai->position_layout, GenAIContract::PositionLayout::THREE_AXIS);
        EXPECT_TRUE(contract.genai->enabled);
        restored->get_rt_info()["gguf_architecture"] = "dspark";
        restored->add_parameters({ov::test::utils::make_param(ov::element::f32, {1, 1, 2, 3}, "dspark_ctx_feat")});
        EXPECT_FALSE(AdaptToGenAI().run_on_model(restored));
    }
}

TEST(GGUFAdaptToGenAI, RejectsMalformedSerializedGenAIContracts) {
    const std::vector<std::pair<std::string, std::string>> invalid{{"version", "2"},
                                                                   {"enabled", "auto"},
                                                                   {"causal_attention", "yes"},
                                                                   {"logits_first", "1"},
                                                                   {"position_layout", "unknown"},
                                                                   {"output_count", "-1"},
                                                                   {"input_count", "1025"}};
    for (const auto& [field, value] : invalid) {
        SCOPED_TRACE(field);
        auto m = build_minimal_gguf_model();
        ov::frontend::gguf::ModelContract contract;
        contract.genai.emplace();
        ov::frontend::gguf::write_model_contract(m.model, contract);
        m.model->set_rt_info(value, {"gguf_model_contract", "genai", field});
        const auto restored = reload_ir_model(m.model);
        EXPECT_THROW(ov::frontend::gguf::read_model_contract(restored), ov::Exception);
    }
    auto m = build_minimal_gguf_model();
    ov::frontend::gguf::ModelContract contract;
    contract.genai.emplace();
    contract.genai->auxiliary_outputs = {{"features", "last_hidden_state", 4}};
    EXPECT_THROW(ov::frontend::gguf::write_model_contract(m.model, contract), ov::Exception);
    contract.genai->auxiliary_outputs = {{"features", "last_hidden_state", 1}, {"features", "mapping", std::nullopt}};
    EXPECT_THROW(ov::frontend::gguf::write_model_contract(m.model, contract), ov::Exception);
    contract.genai->auxiliary_outputs.clear();
    contract.genai->preserved_inputs = {"external_table", "external_table"};
    EXPECT_THROW(ov::frontend::gguf::write_model_contract(m.model, contract), ov::Exception);
}

class GGUFAdaptToGenAIImageMask : public testing::TestWithParam<ImageAttentionMode> {};

TEST_P(GGUFAdaptToGenAIImageMask, RespectsLayerTypeImageGroupsAndCachedPrefix) {
    auto m = build_minimal_gguf_model();
    image_attention_contract(m.model, GetParam());
    m.model->get_rt_info()["gguf_architecture"] = std::string("custom-image-decoder");
    m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_swa_window_key()] = int64_t{3};
    auto mask = find_parameter(m.model, "self_kq_mask");
    auto swa_mask = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask_swa");
    m.model->add_parameters({swa_mask});
    add_probe_result(m.model, mask, "test_probe_global_mask");
    add_probe_result(m.model, swa_mask, "test_probe_sliding_mask");
    AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(m.model);
    name_probe_outputs(m.model);
    ov::Core core;
    for (const auto& node : m.model->get_ops())
        node->get_rt_info().clear();
    std::stringstream xml, weights;
    ov::pass::Serialize(xml, weights).run_on_model(m.model);
    const auto bytes = weights.str();
    ov::Tensor constants(ov::element::u8, {bytes.size()});
    if (!bytes.empty())
        std::memcpy(constants.data(), bytes.data(), bytes.size());
    auto restored = core.read_model(xml.str(), constants);
    for (const auto& model : {m.model, restored}) {
        auto request = core.compile_model(model, "CPU").create_infer_request();
        const std::vector<int64_t> types{0, 1, 1, 1, 1, 0, 1, 1, 0};
        for (size_t past : {0, 3}) {
            auto inputs = make_genai_inputs(types.size(), past);
            inputs.erase("input_ids");
            inputs.emplace("inputs_embeds", ov::Tensor(ov::element::f32, {1, types.size(), 2}));
            ov::Tensor token_types(ov::element::i64, {1, types.size()});
            std::copy(types.begin(), types.end(), token_types.data<int64_t>());
            inputs.emplace("token_type_ids", token_types);
            for (auto& entry : inputs)
                request.set_tensor(entry.first, entry.second);
            request.infer();
            for (size_t layer = 0; layer < 2; ++layer) {
                auto actual = request.get_tensor(layer == 0 ? "test_probe_global_mask" : "test_probe_sliding_mask");
                ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 1, types.size(), past + types.size()}));
                const bool bidirectional = layer == 1 || GetParam() == ImageAttentionMode::GLOBAL_AND_SLIDING;
                SCOPED_TRACE("layer=" + std::to_string(layer) + " past=" + std::to_string(past));
                expect_mask(actual.data<const float>(), types.size(), past + types.size(), [&](size_t q, size_t k) {
                    const bool same_image = k >= past && types[q] == 1 && types[k - past] == 1 &&
                                            ((q <= 4 && k - past <= 4) || (q >= 6 && k - past >= 6));
                    return (k <= past + q && (layer == 0 || k + 3 > past + q)) || (bidirectional && same_image);
                });
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(Contract,
                         GGUFAdaptToGenAIImageMask,
                         testing::Values(ImageAttentionMode::GLOBAL_AND_SLIDING, ImageAttentionMode::SLIDING_ONLY),
                         [](const testing::TestParamInfo<ImageAttentionMode>& info) {
                             return info.param == ImageAttentionMode::GLOBAL_AND_SLIDING ? "GlobalAndSliding"
                                                                                         : "SlidingOnly";
                         });

TEST(GGUFAdaptToGenAI, EmbeddingModeMapsGenAIMultimodalPositionsToGGML) {
    auto m = build_minimal_gguf_model();
    m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_imrope_key()] = true;
    auto positions = find_parameter(m.model, "inp_pos");
    add_probe_result(m.model, positions, "test_probe_rope_positions");
    AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(m.model);
    name_probe_outputs(m.model);
    auto inputs = make_genai_inputs(2, 7);
    inputs.erase("input_ids");
    inputs.emplace("inputs_embeds", make_f32_tensor({1, 2, 2}, {1, 2, 3, 4}));
    ov::Tensor coordinates(ov::element::i64, {4, 1, 2});
    const std::vector<int64_t> data{3, 7, 11, 2, 5, 13, 17, 19};
    std::copy(data.begin(), data.end(), coordinates.data<int64_t>());
    inputs["position_ids"] = coordinates;
    auto request = ov::Core{}.compile_model(m.model, "CPU").create_infer_request();
    for (const auto& [name, tensor] : inputs)
        request.set_tensor(name, tensor);
    request.infer();
    auto actual = request.get_tensor("test_probe_rope_positions");
    ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 1, 1, 8}));
    for (size_t i = 0; i < data.size(); ++i)
        EXPECT_EQ(actual.data<int32_t>()[i], data[(i + 2) % data.size()]);
}

// translate_get_rows's embedding lookup restores ggml's rank-4 form with Unsqueeze(axis=0),
// pinning the leading axis to a literal 1. AdaptToGenAI moves it to axis 1 so it instead mirrors
// input_ids' own (backend-dependent) leading dim -- see FixEmbdAxis in adapt_to_genai.cpp.
TEST(GGUFAdaptToGenAI, PackedTernaryEmbeddingAdaptsForBatchedLookup) {
    constexpr size_t vocab = 4;
    constexpr size_t hidden = 256;
    auto m = build_minimal_gguf_model(vocab, hidden);
    const auto bytes = load_npy<uint8_t>("pq2_0_qbytes");
    ov::Tensor payload(ov::element::u8, {bytes.size()});
    std::memcpy(payload.data(), bytes.data(), bytes.size());
    auto weight = make_weight_node(payload, "PQ2_0", {vocab, hidden});
    auto decoder = SingleOpBuilder()
                       .op("GGML_OP_GET_ROWS")
                       .input("weight", ov::element::f32, {vocab, hidden})
                       .input("inp_tokens", ov::element::i32, {1, 1, 1, -1})
                       .output("embd", ov::element::f32, {1, 1, -1, hidden})
                       .decoder();
    auto tensors = std::make_shared<TensorMap>();
    (*tensors)["weight"] = weight;
    (*tensors)["inp_tokens"] = m.inp_tokens;
    NodeContext context(decoder, tensors);
    auto embedding = op::translate_get_rows(context)[0].get_node_shared_ptr();
    embedding->set_friendly_name(m.embd->get_friendly_name());
    embedding->get_rt_info()["gguf.token_embedding"] = true;
    m.embd->output(0).replace(embedding);
    AdaptToGenAI pass(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(pass.run_on_model(m.model));
    const auto lookup = pass.get_embedding_model();
    ASSERT_TRUE(lookup);
    const auto reference = load_npy<float>("pq2_0_deq");
    const auto ids = make_i64_tensor({2, 3}, {3, 0, 1, 2, 1, 3});
    auto output = run_on_cpu(lookup, {{lookup->input().get_any_name(), ids}});
    ASSERT_EQ(output.get_shape(), (ov::Shape{2, 3, hidden}));
    for (size_t i = 0; i < ids.get_size(); ++i) {
        for (size_t j = 0; j < hidden; ++j)
            EXPECT_FLOAT_EQ(output.data<float>()[i * hidden + j], reference[ids.data<const int64_t>()[i] * hidden + j]);
    }
}

TEST(GGUFAdaptToGenAI, FixesEmbdAxisStructurally) {
    auto m = build_minimal_gguf_model();
    auto embd_gather_input = m.embd->input_value(0);  // survives the Unsqueeze replacement

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));

    const auto logits = ov::as_type_ptr<v1::ReduceSum>(m.model->get_results()[0]->input_value(0).get_node_shared_ptr());
    ASSERT_NE(logits, nullptr);
    EXPECT_EQ(logits->input_value(0), embd_gather_input);
    EXPECT_EQ(embd_gather_input.get_partial_shape(), ov::PartialShape({-1, -1, 2}));
}

// Regression test for the BLOCKER FixEmbdAxis's name-only matcher used to miss: Gemma4 has a
// SECOND embedding-table lookup rooted at inp_tokens (GET_ROWS(per_layer_token_embd.weight,
// inp_tokens) -> "pe_tok_flat"), alongside the main "embd" lookup (GET_ROWS(token_embd.weight,
// inp_tokens)). Both must move their leading axis from 0 to 1 identically; otherwise the two
// disagree on which axis holds the leading placeholder, and their eventual sum (per_layer_embd =
// pe_proj + pe_tok, or ffn_inp = attn_out + embd) broadcasts to a spurious [tokens, tokens, ...]
// shape under PagedAttention instead of [tokens, ...]. FixEmbdAxis must therefore match every
// embedding-table GET_ROWS structurally rooted at inp_tokens, not just the one whose friendly name
// happens to end in "_embd".
TEST(GGUFAdaptToGenAI, FixesEmbdAxisStructurallyForSecondaryInpTokensLookup) {
    auto m = build_minimal_gguf_model(/*vocab=*/4,
                                      /*hidden=*/2,
                                      /*with_inp_out_ids=*/false,
                                      /*with_second_inp_tokens_lookup=*/true);
    ASSERT_NE(m.pe_tok, nullptr);
    auto pe_tok_gather_input = m.pe_tok->input_value(0);  // survives the Unsqueeze replacement

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));

    std::shared_ptr<ov::Node> fixed_pe_tok;
    for (const auto& op : m.model->get_ordered_ops()) {
        if (op->get_friendly_name() == "Unsqueeze_test_pe_tok_flat") {
            fixed_pe_tok = op;
            break;
        }
    }
    ASSERT_NE(fixed_pe_tok, nullptr);
    ASSERT_EQ(fixed_pe_tok->get_type_name(), std::string("Unsqueeze"));
    EXPECT_EQ(fixed_pe_tok->input_value(0), pe_tok_gather_input);  // still the same Gather, unchanged

    auto axis_const = ov::as_type_ptr<v0::Constant>(fixed_pe_tok->input_value(1).get_node_shared_ptr());
    ASSERT_NE(axis_const, nullptr);
    // Same axis (1) as embd's own fix, above -- the two branches must agree.
    EXPECT_EQ(axis_const->cast_vector<int64_t>(), std::vector<int64_t>({1}));
}

// Functional regression test for the bug FixEmbdAxis fixes: under SDPAToPagedAttention,
// input_ids' own leading dim flips from batch (pre-PA, [1, tokens]) to tokens (post-PA rewrite,
// [tokens, 1]). embd's leading axis must flip the same way -- 1 pre-PA, tokens post-PA -- instead
// of staying pinned at 1 regardless, which used to silently fold every extra token into embd's
// trailing (feature) dimension.
TEST(GGUFAdaptToGenAI, EmbdLeadingAxisSelfCorrectsUnderBothLayouts) {
    const int64_t hidden = 3;
    auto m = build_minimal_gguf_model(/*vocab=*/8, hidden);
    // Add the probe Result *before* running the pass: FixEmbdAxis replaces embd's Unsqueeze, and
    // Output::replace() only rewires consumers that already exist at that point.
    auto embd_result = std::make_shared<v0::Result>(m.embd);
    m.model->add_results({embd_result});
    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    m.model->validate_nodes_and_infer_types();

    ov::Core core;
    auto compiled = core.compile_model(m.model, "CPU");
    auto req = compiled.create_infer_request();

    const std::vector<int64_t> tokens{2, 5, 7};
    const size_t T = tokens.size();

    // Pre-PA layout: input_ids [1, tokens] -- axis 1 lands right where the old, unfixed
    // Unsqueeze(axis=0) already put it (indices' own leading axis is already 1 here), so this
    // layout's shape is numerically unchanged from before the fix.
    {
        ov::Tensor t(ov::element::i64, {1, T});
        std::copy(tokens.begin(), tokens.end(), t.data<int64_t>());
        req.set_tensor("input_ids", t);
        req.infer();
        auto embd_out = req.get_tensor(embd_result->output(0));
        EXPECT_EQ(embd_out.get_shape(), ov::Shape({1, 1, T, (size_t)hidden}));
    }

    // Post-PA layout: SDPAToPagedAttention rewrites input_ids to rank-1 [tokens] and splices an
    // Unsqueeze(-1) in front of consumers, so the body sees [tokens, 1]. Feed that shape directly
    // (equivalent to what the rewritten graph would compute) without needing to run the actual
    // SDPAToPagedAttention pass.
    {
        ov::Tensor t(ov::element::i64, {T, 1});
        std::copy(tokens.begin(), tokens.end(), t.data<int64_t>());
        req.set_tensor("input_ids", t);
        req.infer();
        auto embd_out = req.get_tensor(embd_result->output(0));
        // Self-correcting: the leading axis is now T (the real token count), not 1.
        EXPECT_EQ(embd_out.get_shape(), ov::Shape({T, 1, 1, (size_t)hidden}));

        // And the values themselves are unaffected by the reshape -- still exactly the embedding
        // table's rows for these tokens, just addressable at a different leading axis.
        const float* data = embd_out.data<float>();
        for (size_t i = 0; i < T; ++i) {
            for (int64_t h = 0; h < hidden; ++h) {
                EXPECT_FLOAT_EQ(data[i * hidden + h], static_cast<float>(tokens[i] * hidden + h));
            }
        }
    }
}

// llama.cpp's in-layer output-row selection (inp_out_ids) is dropped: every position reaches the
// logits in both the pre-PA ([1, tokens]) and post-PA ([tokens, 1]) layouts, and GenAI selects the
// last token before the LM head, as for Optimum IRs.
TEST(GGUFAdaptToGenAI, InpOutIdsRowSelectionIsLeftToGenAI) {
    const int64_t hidden = 3;
    auto m = build_minimal_gguf_model(/*vocab=*/8, hidden, /*with_inp_out_ids=*/true);
    m.row_select->get_rt_info()["gguf.test_row_select"] = true;
    auto row_result = std::make_shared<v0::Result>(m.row_select);
    m.model->add_results({row_result});
    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    m.model->validate_nodes_and_infer_types();
    for (const auto& parameter : m.model->get_parameters())
        EXPECT_EQ(parameter->output(0).get_names().count("inp_out_ids"), 0);
    const auto& row_rt_info = row_result->get_input_node_ptr(0)->get_rt_info();
    EXPECT_EQ(row_rt_info.count("gguf.test_row_select"), 1);
    EXPECT_EQ(row_rt_info.count("gguf.token_embedding"), 1);

    ov::Core core;
    auto req = core.compile_model(m.model, "CPU").create_infer_request();
    const std::vector<int64_t> tokens{2, 5, 7};
    const size_t T = tokens.size();
    for (const auto& ids_shape : {ov::Shape{1, T}, ov::Shape{T, 1}}) {
        ov::Tensor t(ov::element::i64, ids_shape);
        std::copy(tokens.begin(), tokens.end(), t.data<int64_t>());
        req.set_tensor("input_ids", t);
        req.infer();
        auto row_out = req.get_tensor(row_result->output(0));
        auto logits = req.get_tensor("logits");
        ASSERT_EQ(row_out.get_size(), T * static_cast<size_t>(hidden));
        ASSERT_EQ(logits.get_shape(), (ov::Shape{ids_shape[0], ids_shape[1], 1}));
        for (size_t i = 0; i < T; ++i) {
            float expected = 0.f;
            for (int64_t h = 0; h < hidden; ++h) {
                const auto value = static_cast<float>(tokens[i] * hidden + h);
                EXPECT_FLOAT_EQ(row_out.data<float>()[i * hidden + h], value);
                expected += value;
            }
            EXPECT_FLOAT_EQ(logits.data<float>()[i], expected);
        }
    }
}

// Functional/structural regression test for the whole bug class FixEmbdAxis fixes: a genai-adapted model whose residual
// stream (embd) feeds a REAL attention block (Q/K/V projections, a stateful KV cache, and an actual
// v13::ScaledDotProductAttention) must survive ov::pass::SDPAToPagedAttention -- the exact
// transformation that rewrites input_ids to rank-1 [tokens] and is what actually exposed this bug
// (see the class comment on FixEmbdAxis in adapt_to_genai.cpp). Unlike the tests above, which probe
// embd/row-selection in isolation and hand-feed a [tokens, 1] tensor to simulate the post-PA
// layout, this test lets SDPAToPagedAttention itself perform that rewrite and drives Q all the way
// through a real PagedAttentionExtension node.
//
// Heads=1 and head_size=hidden keep the head-merge trivial. Q/K project through an all-zero
// weight matrix (so every attention score is 0, i.e. uniform weights over the causal window) and V
// projects through the identity matrix (so V's rows are exactly embd's own rows); with a full
// causal mask this makes the attention output for token i exactly mean(embedding_row(token_0..i))
// -- directly exercising whether embd's leading axis threaded correctly into Q/K/V/PagedAttention
// per token, without needing real RoPE weights or a llama.cpp oracle to compute an expected value.
namespace {

std::shared_ptr<ov::Model> build_attention_gguf_model(int64_t vocab,
                                                      int64_t hidden,
                                                      bool auxiliary_tokens = false,
                                                      ov::element::Type type = ov::element::f32,
                                                      float soft_cap = 0.0f,
                                                      bool allow_soft_cap_removal = false) {
    auto inp_tokens = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{1, 1, 1, -1}, "inp_tokens");
    auto inp_pos = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{1, 1, 1, -1}, "inp_pos");
    auto self_kq_mask = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask");
    auto token_len_per_seq = ov::test::utils::make_param(ov::element::i64, ov::PartialShape{1}, "token_len_per_seq");
    auto beam_idx = ov::test::utils::make_param(ov::element::i32, ov::PartialShape{-1}, "beam_idx");

    // Token embedding table: row i is filled with value i (so the expected running-mean output
    // is trivial to compute from the token ids alone).
    std::vector<float> table_values(vocab * hidden);
    for (int64_t v = 0; v < vocab; ++v) {
        for (int64_t h = 0; h < hidden; ++h) {
            table_values[v * hidden + h] = static_cast<float>(v);
        }
    }
    auto vocab_table = v0::Constant::create(type, {(size_t)vocab, (size_t)hidden}, table_values);

    auto squeeze_01 = v0::Constant::create(ov::element::i64, {2}, {0, 1});
    auto axis0 = v0::Constant::create(ov::element::i64, {1}, {0});

    // Mirrors translate_get_rows's embedding-table branch exactly, same as build_minimal_gguf_model.
    auto indices = std::make_shared<v0::Squeeze>(inp_tokens, squeeze_01);
    auto gather = std::make_shared<v8::Gather>(vocab_table, indices, axis0);
    auto embd = std::make_shared<v0::Unsqueeze>(gather, axis0);
    embd->set_friendly_name("embd");
    embd->get_rt_info()["gguf.token_embedding"] = true;

    auto squeeze_axis1 = v0::Constant::create(ov::element::i64, {1}, {1});
    ov::Output<ov::Node> combined = embd;
    if (auxiliary_tokens) {
        auto auxiliary = std::make_shared<v8::Gather>(vocab_table, indices, axis0);
        auto lifted = std::make_shared<v0::Unsqueeze>(auxiliary, axis0);
        lifted->set_friendly_name("per_layer_tokens");
        // Two layers of hidden / 2 values each, as Gemma4's per-layer token embedding.
        lifted->get_rt_info()["gguf.per_layer_token_embedding"] = int64_t{2};
        combined = std::make_shared<v1::Add>(embd, lifted);
    }
    auto embd_3d = std::make_shared<v0::Squeeze>(std::make_shared<v0::Convert>(combined, type), squeeze_axis1);

    std::vector<float> zero_w(hidden * hidden, 0.0f);
    auto w_zero = v0::Constant::create(type, {(size_t)hidden, (size_t)hidden}, zero_w);
    std::vector<float> identity_w(hidden * hidden, 0.0f);
    for (int64_t i = 0; i < hidden; ++i) {
        identity_w[i * hidden + i] = 1.0f;
    }
    auto w_identity = v0::Constant::create(type, {(size_t)hidden, (size_t)hidden}, identity_w);

    // Single-head Q/K/V projection: MatMul -> reshape to [1, tokens, 1, head_size] -> transpose to
    // [1, 1, tokens, head_size].
    auto transpose_0213 = v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
    auto make_projection = [&](const std::shared_ptr<v0::Constant>& weight) {
        auto matmul = std::make_shared<v0::MatMul>(embd_3d, weight, false, true);
        auto heads_shape = v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{0, 0, 1, hidden});
        auto heads = std::make_shared<v1::Reshape>(matmul, heads_shape, true);
        return std::make_shared<v1::Transpose>(heads, transpose_0213);
    };
    auto q = make_projection(w_zero);
    auto k = make_projection(w_zero);
    auto v = make_projection(w_identity);

    // Stateful KV cache: ReadValue -> Gather(beam_idx) -> Concat(-2, cur) -> Assign, exactly what
    // ov::frontend::gguf::pass::MakeStateful emits for a real model.
    auto make_kv_cache = [&](const ov::Output<ov::Node>& cur, const std::string& var_id) {
        auto var =
            std::make_shared<util::Variable>(util::VariableInfo{ov::PartialShape{-1, 1, -1, hidden}, type, var_id});
        auto init_shape = v0::Constant::create(ov::element::i64, {4}, std::vector<int64_t>{1, 1, 0, hidden});
        auto init = std::make_shared<v3::Broadcast>(v0::Constant::create(type, {}, {0.0f}), init_shape);
        auto read = std::make_shared<v6::ReadValue>(init, var);
        auto past = std::make_shared<v8::Gather>(read, beam_idx, axis0, 0);
        auto concat = std::make_shared<v0::Concat>(ov::OutputVector{past, cur}, -2);
        auto assign = std::make_shared<v6::Assign>(concat, var);
        return std::make_pair(ov::Output<ov::Node>(concat), std::static_pointer_cast<Sink>(assign));
    };
    auto [k_concat, k_assign] = make_kv_cache(k, "attn_k_cache.0");
    auto [v_concat, v_assign] = make_kv_cache(v, "attn_v_cache.0");

    auto mask = std::make_shared<v0::Convert>(self_kq_mask, type);
    ov::Output<ov::Node> sdpa;
    if (soft_cap != 0.0f) {
        // translate_flash_attn_ext's soft-cap chain: f32 cap(Q * K^T * scale) + mask -> Softmax -> * V.
        auto to_f32 = [](const ov::Output<ov::Node>& x) {
            return std::make_shared<v0::Convert>(x, ov::element::f32);
        };
        auto k_t = std::make_shared<v1::Transpose>(to_f32(k_concat),
                                                   v0::Constant::create(ov::element::i64, {4}, {0, 1, 3, 2}));
        auto qk = std::make_shared<v0::MatMul>(to_f32(q), k_t);
        auto tanh = std::make_shared<v0::Tanh>(
            std::make_shared<v1::Multiply>(qk, v0::Constant::create(ov::element::f32, {}, {0.125f / soft_cap})));
        auto capped = std::make_shared<v1::Multiply>(tanh, v0::Constant::create(ov::element::f32, {}, {soft_cap}));
        auto softmax = std::make_shared<v8::Softmax>(std::make_shared<v1::Add>(capped, to_f32(mask)), -1);
        sdpa = std::make_shared<v0::MatMul>(softmax, to_f32(v_concat));
    } else {
        auto scale = v0::Constant::create(type, {}, {1.0f});
        sdpa = std::make_shared<v13::ScaledDotProductAttention>(q, k_concat, v_concat, mask, scale, /*causal=*/false);
    }

    // Merge heads back and flatten to [1, tokens, hidden] -- the "logits"-shaped output
    // AdaptToGenAI's final reshape expects.
    auto merged = std::make_shared<v1::Transpose>(sdpa, transpose_0213);
    if (soft_cap != 0.0f && allow_soft_cap_removal)
        merged->get_rt_info()[ov::frontend::gguf::genai_soft_cap_removal_rt_key] = std::string{"true"};
    auto merged_flat_shape = v0::Constant::create(ov::element::i64, {3}, {0, 0, -1});
    auto merged_flat = std::make_shared<v1::Reshape>(merged, merged_flat_shape, true);
    auto result = std::make_shared<v0::Result>(merged_flat);

    return std::make_shared<ov::Model>(
        ov::ResultVector{result},
        ov::SinkVector{k_assign, v_assign},
        ov::ParameterVector{inp_tokens, inp_pos, self_kq_mask, token_len_per_seq, beam_idx});
}

class GGUFAdaptToGenAISlidingWindow : public testing::TestWithParam<std::tuple<bool, ov::element::Type, bool>> {};

TEST_P(GGUFAdaptToGenAISlidingWindow, PreservedByPagedAttention) {
    const auto& [embeds, mask_type, sliced] = GetParam();
    auto model = build_attention_gguf_model(16, 4, false, mask_type);
    auto mask = find_parameter(model, "self_kq_mask");
    auto swa = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask_swa");
    model->add_parameters({swa});
    ov::Output<ov::Node> mask_source = swa;
    if (sliced) {
        mask_source = std::make_shared<v8::Slice>(swa,
                                                  v0::Constant::create(ov::element::i64, {1}, {0}),
                                                  v0::Constant::create(ov::element::i64, {1}, {1}),
                                                  v0::Constant::create(ov::element::i64, {1}, {1}),
                                                  v0::Constant::create(ov::element::i64, {1}, {1}));
    }
    mask->output(0).replace(mask_source);
    image_attention_contract(model, ImageAttentionMode::SLIDING_ONLY);
    model->get_rt_info()[ov::frontend::gguf::pass::gguf_swa_window_key()] = int64_t{64};
    AdaptToGenAI(embeds ? AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS : AdaptToGenAI::InputMode::IDS_TO_LOGITS)
        .run_on_model(model);
    ov::pass::SDPAToPagedAttention(false, false, false).run_on_model(model);
    size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
            const auto window = ov::util::get_constant_from_source(pa->input_value(10));
            ASSERT_NE(window, nullptr);
            EXPECT_EQ(window->cast_vector<int32_t>(), std::vector<int32_t>{64});
            ++count;
        }
    }
    EXPECT_EQ(count, 1);
    for (const auto& node : model->get_ops()) {
        if (const auto pa = ov::as_type_ptr<ov::op::PagedAttentionExtension>(node)) {
            auto window_model =
                std::make_shared<ov::Model>(ov::OutputVector{pa->input_value(10)}, ov::ParameterVector{});
            ov::pass::ConstantFolding().run_on_model(window_model);
            const auto window =
                ov::as_type_ptr<v0::Constant>(window_model->get_results()[0]->get_input_node_shared_ptr(0));
            ASSERT_NE(window, nullptr);
            EXPECT_EQ(window->cast_vector<int32_t>(), std::vector<int32_t>{64});
        }
    }
}

class GGUFAdaptToGenAIImageWindow : public testing::TestWithParam<bool> {};

TEST_P(GGUFAdaptToGenAIImageWindow, MatchesSDPAAndPagedAttention) {
    const bool paged = GetParam();
#if defined(OPENVINO_ARCH_ARM64)
    if (paged && !ov::with_cpu_sve())
        GTEST_SKIP() << "CPU PagedAttention requires SVE on ARM64";
#elif !defined(OPENVINO_ARCH_X86_64)
    if (paged)
        GTEST_SKIP() << "CPU PagedAttention requires x86-64 or ARM64 with SVE";
#endif
    const size_t hidden = 4;
    const std::vector<int32_t> types{0, 1, 1, 1, 1, 0, 1, 1, 0};
    const auto length = types.size();
    ov::Core core;
    auto model = build_attention_gguf_model(16, hidden);
    auto mask = find_parameter(model, "self_kq_mask");
    auto swa = ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask_swa");
    model->add_parameters({swa});
    mask->output(0).replace(swa->output(0));
    image_attention_contract(model, ImageAttentionMode::SLIDING_ONLY);
    model->get_rt_info()[ov::frontend::gguf::pass::gguf_swa_window_key()] = int64_t{3};
    AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(model);
    if (paged)
        ov::pass::SDPAToPagedAttention(false, false, false).run_on_model(model);
    auto compiled = core.compile_model(model,
                                       "CPU",
                                       ov::hint::inference_precision(ov::element::f32),
                                       ov::hint::kv_cache_precision(ov::element::f32));
    auto request = compiled.create_infer_request();
    for (const auto& input : compiled.inputs()) {
        const auto name = input.get_any_name();
        if (name == "inputs_embeds") {
            ov::Tensor tensor(ov::element::f32, paged ? ov::Shape{length, hidden} : ov::Shape{1, length, hidden});
            for (size_t i = 0; i < tensor.get_size(); ++i)
                tensor.data<float>()[i] = static_cast<float>(i / hidden);
            request.set_tensor(input, tensor);
        } else if (name == "token_type_ids" || name == "position_ids") {
            ov::Tensor tensor(input.get_element_type(),
                              input.get_partial_shape().rank() == 1 ? ov::Shape{length} : ov::Shape{1, length});
            for (size_t i = 0; i < length; ++i) {
                const auto value = name == "token_type_ids" ? types[i] : static_cast<int32_t>(i);
                if (tensor.get_element_type() == ov::element::i32)
                    tensor.data<int32_t>()[i] = value;
                else
                    tensor.data<int64_t>()[i] = value;
            }
            request.set_tensor(input, tensor);
        } else if (name == "attention_mask") {
            ov::Tensor tensor(ov::element::i64, {1, length});
            std::fill_n(tensor.data<int64_t>(), length, 1);
            request.set_tensor(input, tensor);
        } else if (name.find("key_cache.") == 0 || name.find("value_cache.") == 0) {
            auto shape = input.get_partial_shape();
            shape[0] = 1;
            request.set_tensor(input, ov::Tensor(input.get_element_type(), shape.get_shape()));
        } else {
            std::vector<int32_t> values;
            if (name == "beam_idx" || name == "past_lens" || name == "block_indices")
                values = {0};
            else if (name == "subsequence_begins")
                values = {0, static_cast<int32_t>(length)};
            else if (name == "block_indices_begins")
                values = {0, 1};
            else if (name == "max_context_len")
                values = {static_cast<int32_t>(length)};
            else
                FAIL() << "Unexpected input: " << name;
            const auto shape = input.get_partial_shape().rank() == 0 ? ov::Shape{} : ov::Shape{values.size()};
            ov::Tensor tensor(ov::element::i32, shape);
            std::copy(values.begin(), values.end(), tensor.data<int32_t>());
            request.set_tensor(input, tensor);
        }
    }
    request.infer();
    const auto output = request.get_output_tensor(0);
    ASSERT_EQ(output.get_size(), length * hidden);
    for (size_t q = 0; q < length; ++q) {
        float sum = 0;
        size_t count = 0;
        for (size_t k = 0; k < length; ++k) {
            const bool same_image = types[q] == 1 && types[k] == 1 && ((q <= 4 && k <= 4) || (q >= 6 && k >= 6));
            if ((k <= q && k + 3 > q) || same_image) {
                sum += static_cast<float>(k);
                ++count;
            }
        }
        for (size_t h = 0; h < hidden; ++h)
            EXPECT_NEAR(output.data<const float>()[q * hidden + h], sum / count, 1e-5f);
    }
}

INSTANTIATE_TEST_SUITE_P(SDPAAndPagedAttention,
                         GGUFAdaptToGenAIImageWindow,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "PagedAttention" : "SDPA";
                         });

INSTANTIATE_TEST_SUITE_P(GGUFAdaptToGenAI,
                         GGUFAdaptToGenAISlidingWindow,
                         testing::Combine(testing::Bool(),
                                          testing::Values(ov::element::f32, ov::element::f16, ov::element::bf16),
                                          testing::Bool()));

constexpr float lm_head_soft_cap = 5.0f;
constexpr float lm_head_logit_scale = 0.5f;

enum class LmHeadTail { Plain, Softcap, ScaledSoftcap };

bool has_softcap(LmHeadTail tail) {
    return tail != LmHeadTail::Plain;
}

float lm_head_weight(int64_t row, int64_t col) {
    return 0.25f * static_cast<float>(row - col);
}

// Replaces the logits Result's input with the LM head as the frontend emits it: a rank-4
// [1, 1, tokens, hidden] MatMul against [vocab, hidden], optionally followed by Gemma's final-logit
// softcap with [1, 1, 1, 1] scale constants, optionally after a logit scale (Muse-Glimmer).
void attach_lm_head(const std::shared_ptr<ov::Model>& model,
                    const ov::Output<ov::Node>& hidden_states,
                    int64_t vocab,
                    int64_t hidden,
                    LmHeadTail tail) {
    ov::Output<ov::Node> hidden_4d = hidden_states;
    if (hidden_states.get_partial_shape().size() == 3) {
        hidden_4d = std::make_shared<v0::Unsqueeze>(hidden_states, v0::Constant::create(ov::element::i64, {1}, {0}));
    }
    std::vector<float> weight(vocab * hidden);
    for (int64_t v = 0; v < vocab; ++v) {
        for (int64_t h = 0; h < hidden; ++h) {
            weight[v * hidden + h] = lm_head_weight(v, h);
        }
    }
    ov::Output<ov::Node> logits =
        std::make_shared<v0::MatMul>(hidden_4d,
                                     v0::Constant::create(ov::element::f32, {(size_t)vocab, (size_t)hidden}, weight),
                                     false,
                                     true);
    if (tail == LmHeadTail::ScaledSoftcap) {
        logits =
            std::make_shared<v1::Multiply>(logits,
                                           v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {lm_head_logit_scale}));
    }
    if (has_softcap(tail)) {
        auto scale_down = v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {1.0f / lm_head_soft_cap});
        auto scale_up = v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {lm_head_soft_cap});
        logits = std::make_shared<v1::Multiply>(logits, scale_down);
        logits = std::make_shared<v0::Tanh>(logits);
        logits = std::make_shared<v1::Multiply>(logits, scale_up);
    }
    model->get_results()[0]->input(0).replace_source_output(logits);
    model->validate_nodes_and_infer_types();
}

// Returns the MatMul when GenAI's gather/slice-before-matmul can find it (see AdaptToGenAI).
std::shared_ptr<v0::MatMul> find_genai_lm_head(const std::shared_ptr<ov::Model>& model, LmHeadTail tail) {
    auto node = model->get_results()[0]->get_input_node_shared_ptr(0);
    if (has_softcap(tail)) {
        const auto scale_up = ov::as_type_ptr<v1::Multiply>(node);
        if (!scale_up) {
            return nullptr;
        }
        const auto tanh = ov::as_type_ptr<v0::Tanh>(scale_up->get_input_node_shared_ptr(0));
        if (!tanh) {
            return nullptr;
        }
        const auto scale_down = ov::as_type_ptr<v1::Divide>(tanh->get_input_node_shared_ptr(0));
        if (!scale_down) {
            return nullptr;
        }
        node = scale_down->get_input_node_shared_ptr(0);
        if (tail == LmHeadTail::ScaledSoftcap) {
            const auto logit_scale = ov::as_type_ptr<v1::Multiply>(node);
            if (!logit_scale) {
                return nullptr;
            }
            node = logit_scale->get_input_node_shared_ptr(0);
        }
    }
    auto matmul = ov::as_type_ptr<v0::MatMul>(node);
    if (!matmul || matmul->get_input_partial_shape(0).size() != 3) {
        return nullptr;
    }
    return matmul;
}

}  // namespace

TEST(GGUFAdaptToGenAI, PackedTernaryEmbeddingSurvivesPagedAttentionPrefill) {
    constexpr size_t vocab = 4;
    constexpr size_t hidden = 256;
    auto model = build_attention_gguf_model(vocab, hidden);
    const auto bytes = load_npy<uint8_t>("pq2_0_qbytes");
    ov::Tensor payload(ov::element::u8, {bytes.size()});
    std::memcpy(payload.data(), bytes.data(), bytes.size());
    auto weight = make_weight_node(payload, "PQ2_0", {vocab, hidden});
    std::shared_ptr<ov::Node> old_embedding;
    for (const auto& node : model->get_ops()) {
        if (node->get_friendly_name() == "embd")
            old_embedding = node;
    }
    ASSERT_TRUE(old_embedding);
    const auto indices = old_embedding->input_value(0).get_node_shared_ptr()->input_value(1);
    auto embedding = std::make_shared<v0::Unsqueeze>(gather_weight_rows(weight, indices),
                                                     v0::Constant::create(ov::element::i64, {1}, {0}));
    embedding->set_friendly_name("embd");
    embedding->get_rt_info()["gguf.token_embedding"] = true;
    old_embedding->output(0).replace(embedding);
    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    ASSERT_TRUE(ov::pass::SDPAToPagedAttention().run_on_model(model));
    auto ids = find_parameter(model, "input_ids");
    ASSERT_TRUE(ids);
    ids->set_partial_shape({3});
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    size_t attention_count = 0;
    for (const auto& node : model->get_ops()) {
        if (auto attention = ov::as_type_ptr<PagedAttentionExtension>(node)) {
            ++attention_count;
            EXPECT_EQ(attention->get_input_partial_shape(0), (ov::PartialShape{3, hidden}));
        }
    }
    EXPECT_EQ(attention_count, 1);
}

TEST(GGUFAdaptToGenAI, SurvivesSDPAToPagedAttentionWithRealAttentionBlock) {
    const int64_t vocab = 8;
    const int64_t hidden = 4;
    auto model = build_attention_gguf_model(vocab, hidden);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    // Run the real transformation this bug was found under -- it rewrites input_ids (and every
    // Parameter/subgraph derived from it, including embd) from [1, tokens] to rank-1 [tokens], and
    // requires the whole attention block (Q/K/V, KV cache, SDPA) to be shape-consistent under that
    // rewrite.
    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SDPAToPagedAttention>();
    ASSERT_NO_THROW(pass_manager.run_passes(model));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());

    std::shared_ptr<PagedAttentionExtension> pa;
    for (const auto& op : model->get_ordered_ops()) {
        if (auto node = ov::as_type_ptr<PagedAttentionExtension>(op)) {
            pa = node;
        }
    }
    ASSERT_NE(pa, nullptr);

    // Q (input 0) is [B_token, H*S]: its leading dim must be the flattened per-token axis, not a
    // dimension carrying head*hidden data mistakenly folded from a corrupted [tokens, tokens, ...]
    // broadcast -- i.e. its trailing dim must stay exactly hidden (H=1 head).
    const auto& q_shape = pa->get_input_partial_shape(0);
    ASSERT_TRUE(q_shape.rank().is_static());
    EXPECT_EQ(q_shape.rank().get_length(), 2);
    if (q_shape[1].is_static()) {
        EXPECT_EQ(q_shape[1].get_length(), hidden);
    }
}

TEST(GGUFAdaptToGenAI, NativeCompressedHeadSupportsSampledTokenSelection) {
    constexpr int64_t vocab = 16;
    constexpr int64_t hidden = 256;
    auto model = build_attention_gguf_model(vocab, hidden);
    auto hidden_4d = std::make_shared<v0::Unsqueeze>(model->get_results()[0]->input_value(0),
                                                  v0::Constant::create(ov::element::i64, {1}, {0}));
    auto weight = std::make_shared<v0::Constant>(ov::element::gguf_q4_k, ov::Shape{vocab, hidden});
    auto absent = std::make_shared<v0::Constant>(ov::element::f32, ov::Shape{0});
    auto scale = v0::Constant::create(ov::element::f32, {1}, {1.f});
    auto head = std::make_shared<ov::op::internal::FullyConnectedCompressed>(hidden_4d, weight, absent, scale,
                                                                         ov::element::f32);
    model->get_results()[0]->input(0).replace_source_output(head);
    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    ASSERT_EQ(model->get_results()[0]->get_input_node_shared_ptr(0), head);
    ASSERT_EQ(head->get_input_partial_shape(0).rank().get_length(), 3);
    ASSERT_EQ(head->get_rt_info().count("gguf_lm_head"), 1u);
    EXPECT_EQ(head->get_input_node_shared_ptr(1), weight);
    ov::pass::SDPAToPagedAttention().run_on_model(model);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    auto indices = std::make_shared<v0::Parameter>(ov::element::i64, ov::Shape{2});
    auto gather = std::make_shared<v8::Gather>(head->input_value(0), indices,
                                             v0::Constant::create(ov::element::i64, {1}, {0}));
    head->input(0).replace_source_output(gather);
    model->add_parameters({indices});
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_EQ(model->get_output_partial_shape(0), (ov::PartialShape{2, -1, vocab}));
}


class GGUFAdaptToGenAISoftCappedAttention : public ::testing::TestWithParam<ov::element::Type> {};

// Gemma2 attention soft cap: the decomposed attention becomes SDPA, as in Optimum IRs, so
// SDPAToPagedAttention can convert it.
TEST_P(GGUFAdaptToGenAISoftCappedAttention, BecomesSDPAForPagedAttention) {
    const auto type = GetParam();
    auto model = build_attention_gguf_model(8, 4, false, type, 50.0f, true);
    std::shared_ptr<ov::Node> softmax, tanh;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::as_type_ptr<v8::Softmax>(op))
            softmax = op;
        if (ov::as_type_ptr<v0::Tanh>(op))
            tanh = op;
    }
    ASSERT_NE(softmax, nullptr);
    ASSERT_NE(tanh, nullptr);
    softmax->get_rt_info()["test.attention"] = true;
    const auto qk = tanh->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
    qk->get_input_node_shared_ptr(0)->get_rt_info()["test.q_convert"] = true;
    const auto q = qk->get_input_node_shared_ptr(0)->input_value(0);
    const auto k = qk->get_input_node_shared_ptr(1)->get_input_node_shared_ptr(0)->input_value(0);
    const auto v =
        softmax->output(0).get_target_inputs().begin()->get_node()->get_input_node_shared_ptr(1)->input_value(0);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    std::shared_ptr<v13::ScaledDotProductAttention> sdpa;
    for (const auto& op : model->get_ordered_ops()) {
        EXPECT_FALSE(op->get_rt_info().count(ov::frontend::gguf::genai_soft_cap_removal_rt_key));
        EXPECT_EQ(ov::as_type_ptr<v0::Tanh>(op), nullptr);
        EXPECT_EQ(ov::as_type_ptr<v8::Softmax>(op), nullptr);
        if (const auto node = ov::as_type_ptr<v13::ScaledDotProductAttention>(op))
            sdpa = node;
    }
    ASSERT_NE(sdpa, nullptr);
    EXPECT_EQ(sdpa->get_output_element_type(0), type);
    EXPECT_EQ(sdpa->input_value(0), q);
    EXPECT_EQ(sdpa->input_value(1), k);
    EXPECT_EQ(sdpa->input_value(2), v);
    EXPECT_EQ(sdpa->get_input_element_type(3), type);
    EXPECT_FALSE(sdpa->get_causal());
    const auto scale = ov::util::get_constant_from_source(sdpa->input_value(4));
    ASSERT_NE(scale, nullptr);
    EXPECT_FLOAT_EQ(scale->cast_vector<float>()[0], 0.125f);

    // SDPA -> Transpose(0,2,1,3) [-> Convert(f32)] replaces the chain and inherits its rt_info.
    std::vector<std::shared_ptr<ov::Node>> replacement{sdpa};
    ASSERT_EQ(sdpa->output(0).get_target_inputs().size(), 1);
    auto node = sdpa->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
    const auto transpose = ov::as_type_ptr<v1::Transpose>(node);
    ASSERT_NE(transpose, nullptr);
    const auto order = ov::util::get_constant_from_source(transpose->input_value(1));
    ASSERT_NE(order, nullptr);
    EXPECT_EQ(order->cast_vector<int64_t>(), (std::vector<int64_t>{0, 2, 1, 3}));
    replacement.push_back(transpose);
    if (type != ov::element::f32) {
        node = transpose->output(0).get_target_inputs().begin()->get_node()->shared_from_this();
        ASSERT_NE(ov::as_type_ptr<v0::Convert>(node), nullptr);
        EXPECT_EQ(node->get_output_element_type(0), ov::element::f32);
        replacement.push_back(node);
    }
    for (const auto& item : replacement) {
        EXPECT_TRUE(item->get_rt_info().count("test.attention")) << item;
        EXPECT_TRUE(item->get_rt_info().count("test.q_convert")) << item;
    }
    EXPECT_EQ(model->get_results()[0]->get_output_element_type(0), ov::element::f32);

    ov::pass::Manager pass_manager;
    pass_manager.register_pass<ov::pass::SDPAToPagedAttention>();
    ASSERT_NO_THROW(pass_manager.run_passes(model));
    size_t pa_count = 0;
    for (const auto& op : model->get_ordered_ops())
        pa_count += ov::as_type_ptr<PagedAttentionExtension>(op) != nullptr;
    EXPECT_EQ(pa_count, 1);
}

TEST_P(GGUFAdaptToGenAISoftCappedAttention, KeepsExactSoftCapOnRequest) {
    auto model = build_attention_gguf_model(8, 4, false, GetParam(), 50.0f, true);
    ASSERT_TRUE(AdaptToGenAI(AdaptToGenAI::InputMode::IDS_TO_LOGITS, true).run_on_model(model));
    size_t tanh_count = 0, sdpa_count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        tanh_count += ov::as_type_ptr<v0::Tanh>(op) != nullptr;
        sdpa_count += ov::as_type_ptr<v13::ScaledDotProductAttention>(op) != nullptr;
    }
    EXPECT_EQ(tanh_count, 1);
    EXPECT_EQ(sdpa_count, 0);
}

TEST_P(GGUFAdaptToGenAISoftCappedAttention, KeepsUnmarkedSoftCap) {
    auto model = build_attention_gguf_model(8, 4, false, GetParam(), 50.0f);
    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    size_t tanh_count = 0, sdpa_count = 0;
    for (const auto& op : model->get_ordered_ops()) {
        tanh_count += ov::as_type_ptr<v0::Tanh>(op) != nullptr;
        sdpa_count += ov::as_type_ptr<v13::ScaledDotProductAttention>(op) != nullptr;
    }
    EXPECT_EQ(tanh_count, 1);
    EXPECT_EQ(sdpa_count, 0);
}

TEST_P(GGUFAdaptToGenAISoftCappedAttention, RemovesMarkedSoftCapAfterIRReload) {
    for (const auto cap : {50.0f, 4.0f}) {
        SCOPED_TRACE(cap);
        for (const bool compressed : {false, true}) {
            SCOPED_TRACE(compressed);
            auto model = build_attention_gguf_model(8, 4, false, GetParam(), cap, true);
            if (compressed)
                ov::pass::compress_model_to_f16(model, true);
            auto restored = ov_gguf_test::reload_ir_model(model);
            if (compressed) {
                std::shared_ptr<v0::Tanh> tanh;
                for (const auto& op : restored->get_ordered_ops()) {
                    if (auto node = ov::as_type_ptr<v0::Tanh>(op))
                        tanh = node;
                }
                ASSERT_NE(tanh, nullptr);
                const auto& consumers = tanh->output(0).get_target_inputs();
                ASSERT_EQ(consumers.size(), 1);
                auto post_scale =
                    ov::as_type_ptr<v0::Convert>(consumers.begin()->get_node()->get_input_node_shared_ptr(1));
                ASSERT_NE(post_scale, nullptr);
                EXPECT_EQ(post_scale->get_input_element_type(0), ov::element::f16);
                EXPECT_EQ(post_scale->get_output_element_type(0), ov::element::f32);
                if (cap == 4.0f) {
                    auto pre_scale =
                        ov::as_type_ptr<v0::Convert>(tanh->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(1));
                    ASSERT_NE(pre_scale, nullptr);
                    EXPECT_EQ(pre_scale->get_input_element_type(0), ov::element::f16);
                    EXPECT_EQ(pre_scale->get_output_element_type(0), ov::element::f32);
                }
            }
            ASSERT_TRUE(AdaptToGenAI().run_on_model(restored));
            size_t tanh_count = 0, sdpa_count = 0;
            std::shared_ptr<v13::ScaledDotProductAttention> sdpa;
            for (const auto& op : restored->get_ordered_ops()) {
                tanh_count += ov::as_type_ptr<v0::Tanh>(op) != nullptr;
                if (auto node = ov::as_type_ptr<v13::ScaledDotProductAttention>(op)) {
                    sdpa = node;
                    ++sdpa_count;
                }
            }
            EXPECT_EQ(tanh_count, 0);
            ASSERT_EQ(sdpa_count, 1);
            const auto scale = ov::util::get_constant_from_source(sdpa->input_value(4));
            ASSERT_NE(scale, nullptr);
            EXPECT_FLOAT_EQ(scale->cast_vector<float>()[0], 0.125f);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(GGUFAdaptToGenAI,
                         GGUFAdaptToGenAISoftCappedAttention,
                         ::testing::Values(ov::element::f32, ov::element::f16));

class GGUFAdaptToGenAILmHead : public ::testing::TestWithParam<LmHeadTail> {};

// Without the rank-3 Result <- MatMul form, GenAI can't select the sampled tokens before the LM
// head, and PagedAttention prefill projects every prompt token to vocab.
TEST_P(GGUFAdaptToGenAILmHead, ExposesHeadForGenAITokenSelection) {
    const auto tail = GetParam();
    const int64_t vocab = 6, hidden = 3;
    auto m = build_minimal_gguf_model(vocab, hidden);
    attach_lm_head(m.model, m.embd, vocab, hidden, tail);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    ASSERT_NO_THROW(m.model->validate_nodes_and_infer_types());
    ASSERT_EQ(m.model->get_results().size(), 1);
    const auto head = find_genai_lm_head(m.model, tail);
    ASSERT_NE(head, nullptr);
    ASSERT_EQ(head->get_rt_info().count("gguf_lm_head"), 1u);
    EXPECT_TRUE(head->get_rt_info().at("gguf_lm_head").as<bool>());
    if (has_softcap(tail)) {
        const auto tanh = m.model->get_results()[0]->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
        const auto divisor = ov::as_type_ptr<v0::Constant>(tanh->get_input_node_ptr(0)->get_input_node_shared_ptr(1));
        ASSERT_NE(divisor, nullptr);
        EXPECT_FLOAT_EQ(divisor->cast_vector<float>()[0], lm_head_soft_cap);
    }

    ov::Core core;
    auto request =
        core.compile_model(m.model, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    const size_t length = 3;
    for (const auto& [name, tensor] : make_genai_inputs(length)) {
        request.set_tensor(name, tensor);
    }
    request.infer();
    const auto logits = request.get_tensor("logits");
    ASSERT_EQ(logits.get_shape(), (ov::Shape{1, length, (size_t)vocab}));
    for (size_t token = 0; token < length; ++token) {
        for (int64_t v = 0; v < vocab; ++v) {
            float expected = 0.0f;
            for (int64_t h = 0; h < hidden; ++h) {
                expected += lm_head_weight(v, h) * static_cast<float>(token * hidden + h);
            }
            if (tail == LmHeadTail::ScaledSoftcap) {
                expected *= lm_head_logit_scale;
            }
            if (has_softcap(tail)) {
                expected = lm_head_soft_cap * std::tanh(expected / lm_head_soft_cap);
            }
            EXPECT_NEAR(logits.data<float>()[token * vocab + v], expected, 1e-4f);
        }
    }
}

// GenAI applies its token selection after SDPAToPagedAttention, so the head must keep its form there.
TEST_P(GGUFAdaptToGenAILmHead, KeepsHeadFormThroughSDPAToPagedAttention) {
    const auto tail = GetParam();
    const int64_t vocab = 8, hidden = 4;
    auto model = build_attention_gguf_model(vocab, hidden);
    attach_lm_head(model, model->get_results()[0]->input_value(0), vocab, hidden, tail);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    ASSERT_TRUE(ov::pass::SDPAToPagedAttention().run_on_model(model));
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_NE(find_genai_lm_head(model, tail), nullptr);
}

static std::string lm_head_tail_name(const ::testing::TestParamInfo<LmHeadTail>& info) {
    switch (info.param) {
    case LmHeadTail::Plain:
        return "Plain";
    case LmHeadTail::Softcap:
        return "Softcap";
    default:
        return "ScaledSoftcap";
    }
}

INSTANTIATE_TEST_SUITE_P(Tail,
                         GGUFAdaptToGenAILmHead,
                         ::testing::Values(LmHeadTail::Plain, LmHeadTail::Softcap, LmHeadTail::ScaledSoftcap),
                         lm_head_tail_name);

class GGUFAdaptToGenAIScaledLmHead : public ::testing::TestWithParam<float> {};

TEST_P(GGUFAdaptToGenAIScaledLmHead, ExposesHeadForTokenSelectionAndPreservesLogits) {
    const int64_t vocab = 6, hidden = 3;
    auto m = build_minimal_gguf_model(vocab, hidden);
    attach_lm_head(m.model, m.embd, vocab, hidden, LmHeadTail::Plain);
    const auto head = m.model->get_results()[0]->input_value(0);
    auto scaled =
        std::make_shared<v1::Multiply>(head, v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {GetParam()}));
    m.model->get_results()[0]->input(0).replace_source_output(scaled);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    ASSERT_NE(find_genai_lm_head(m.model, LmHeadTail::Plain), nullptr);
    auto request = ov::Core{}
                       .compile_model(m.model, "CPU", ov::hint::inference_precision(ov::element::f32))
                       .create_infer_request();
    const size_t length = 3;
    for (const auto& [name, tensor] : make_genai_inputs(length)) {
        request.set_tensor(name, tensor);
    }
    request.infer();
    const auto logits = request.get_tensor("logits");
    ASSERT_EQ(logits.get_shape(), (ov::Shape{1, length, (size_t)vocab}));
    for (size_t token = 0; token < length; ++token) {
        for (int64_t v = 0; v < vocab; ++v) {
            float expected = 0.f;
            for (int64_t h = 0; h < hidden; ++h) {
                expected += lm_head_weight(v, h) * static_cast<float>(token * hidden + h);
            }
            EXPECT_NEAR(logits.data<float>()[token * vocab + v], expected * GetParam(), 1e-4f);
        }
    }
}

TEST_P(GGUFAdaptToGenAIScaledLmHead, KeepsHeadVisibleAfterPagedAttentionConversion) {
    const int64_t vocab = 8, hidden = 4;
    auto model = build_attention_gguf_model(vocab, hidden);
    attach_lm_head(model, model->get_results()[0]->input_value(0), vocab, hidden, LmHeadTail::Plain);
    const auto head = model->get_results()[0]->input_value(0);
    auto scaled =
        std::make_shared<v1::Multiply>(head, v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {GetParam()}));
    model->get_results()[0]->input(0).replace_source_output(scaled);

    ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
    ASSERT_TRUE(ov::pass::SDPAToPagedAttention().run_on_model(model));
    ASSERT_NE(find_genai_lm_head(model, LmHeadTail::Plain), nullptr);
}

INSTANTIATE_TEST_SUITE_P(OutputScale, GGUFAdaptToGenAIScaledLmHead, ::testing::Values(0.25f, 1.5f));

TEST(GGUFAdaptToGenAI, SharedHeadRetainsSeparateOutputScale) {
    auto m = build_minimal_gguf_model(6, 3);
    attach_lm_head(m.model, m.embd, 6, 3, LmHeadTail::Plain);
    const auto head = m.model->get_results()[0]->input_value(0);
    ov::frontend::gguf::name_output(head.get_node_shared_ptr(), "unscaled_logits");
    auto scaled = std::make_shared<v1::Multiply>(head, v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {0.25f}));
    m.model->get_results()[0]->input(0).replace_source_output(scaled);
    m.model->add_results({std::make_shared<v0::Result>(head)});

    ASSERT_TRUE(AdaptToGenAI().run_on_model(m.model));
    EXPECT_NE(ov::as_type_ptr<v1::Multiply>(m.model->get_results()[0]->get_input_node_shared_ptr(0)), nullptr);
    EXPECT_FALSE(ov::is_type<v1::Multiply>(head.get_node_shared_ptr()->get_input_node_shared_ptr(0)));
}

// The per-layer token lookup becomes a per_layer_inputs input, so the language model takes
// embeddings only, and the unmodified PagedAttention conversion applies as for optimum-intel.
TEST(GGUFAdaptToGenAI, PagedAttentionFlattensEmbeddingsWithPerLayerInputs) {
    auto model = build_attention_gguf_model(8, 1536, true);
    image_attention_contract(model, ImageAttentionMode::CAUSAL);
    ASSERT_TRUE(AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(model));
    ASSERT_EQ(find_parameter(model, "input_ids"), nullptr);
    ASSERT_EQ(model->input("inputs_embeds").get_partial_shape().rank().get_length(), 3);
    ASSERT_EQ(model->input("per_layer_inputs").get_partial_shape(), (ov::PartialShape{-1, -1, 2, 768}));
    // llama.cpp keeps E2B/E4B image attention causal.
    ASSERT_EQ(find_parameter(model, "token_type_ids"), nullptr);
    ASSERT_TRUE(ov::pass::SDPAToPagedAttention().run_on_model(model));
    EXPECT_EQ(model->input("inputs_embeds").get_partial_shape(), (ov::PartialShape{-1, -1}));
    // GenAI's continuous batching supplies per_layer_inputs as [tokens, 1, layers, width].
    EXPECT_NO_THROW(
        model->reshape({{"inputs_embeds", {5, 1536}}, {"per_layer_inputs", {5, 1, 2, 768}}, {"position_ids", {5}}}));
    EXPECT_NO_THROW(model->validate_nodes_and_infer_types());
}

class GGUFAdaptToGenAIImageAttentionContract
    : public ::testing::TestWithParam<std::tuple<int64_t, ImageAttentionMode>> {};

TEST_P(GGUFAdaptToGenAIImageAttentionContract, UsesDeclaredSemanticsForAnyEmbeddingWidth) {
    const auto& [hidden, mode] = GetParam();
    auto model = build_attention_gguf_model(8, hidden, true);
    image_attention_contract(model, mode);
    model->get_rt_info()["gguf_architecture"] = std::string("custom-image-decoder");
    ASSERT_TRUE(AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(model));
    EXPECT_EQ(find_parameter(model, "token_type_ids") == nullptr, mode == ImageAttentionMode::CAUSAL);
}

INSTANTIATE_TEST_SUITE_P(EmbeddingWidth,
                         GGUFAdaptToGenAIImageAttentionContract,
                         ::testing::Combine(::testing::Values(int64_t{32}, int64_t{1536}, int64_t{2560}),
                                            ::testing::Values(ImageAttentionMode::CAUSAL,
                                                              ImageAttentionMode::GLOBAL_AND_SLIDING,
                                                              ImageAttentionMode::SLIDING_ONLY)));

TEST(GGUFAdaptToGenAI, SequenceOutputsUseDeclaredContractBeforeAndAfterReload) {
    auto native = build_minimal_gguf_model();
    native.embd->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0)->set_friendly_name("token_embd.weight");
    auto features = std::make_shared<v1::Multiply>(native.embd, v0::Constant::create(ov::element::f32, {}, {2.f}));
    ov::frontend::gguf::name_output(features, "decoder_features");
    features->output(0).set_names({"decoder_features", "features_alias", "extra_alias"});
    auto summary = std::make_shared<v1::Multiply>(native.embd, v0::Constant::create(ov::element::f32, {}, {3.f}));
    ov::frontend::gguf::name_output(summary, "decoder_summary");
    native.model->add_results({std::make_shared<v0::Result>(features), std::make_shared<v0::Result>(summary)});
    native.model->get_rt_info()["gguf_architecture"] = std::string("custom-sequence-decoder");
    ov::frontend::gguf::ModelContract contract;
    contract.sequence_outputs = {"decoder_features", "features_alias", "decoder_summary"};
    contract.genai.emplace();
    contract.genai->auxiliary_outputs = {{"features_alias", "renamed_features", 1}};
    ov::frontend::gguf::write_model_contract(native.model, contract);
    for (const bool reload : {false, true}) {
        for (const auto mode : {AdaptToGenAI::InputMode::IDS_TO_LOGITS, AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS}) {
            auto model = reload ? ov_gguf_test::reload_ir_model(native.model) : native.model->clone();
            EXPECT_EQ(ov::frontend::gguf::read_model_contract(model).sequence_outputs, contract.sequence_outputs);
            AdaptToGenAI adapter(mode);
            ASSERT_TRUE(adapter.run_on_model(model));
            EXPECT_EQ(model->output("decoder_features").get_partial_shape().rank(), 3);
            EXPECT_EQ(model->output(0).get_any_name(), "logits");
            EXPECT_EQ(model->output("features_alias"), model->output("decoder_features"));
            EXPECT_EQ(model->output("extra_alias"), model->output("decoder_features"));
            EXPECT_EQ(model->output("renamed_features"), model->output("decoder_features"));
            auto request = ov::Core{}.compile_model(model, "CPU").create_infer_request();
            for (const size_t batch : {1, 2}) {
                for (const size_t length : {3, 1}) {
                    ov::Tensor ids(ov::element::i64, {batch, length});
                    ov::Tensor embeddings(ov::element::f32, {batch, length, 2});
                    ov::Tensor positions(ov::element::i64, {batch, length});
                    ov::Tensor mask(ov::element::i64, {batch, length});
                    ov::Tensor beams(ov::element::i32, {batch});
                    for (size_t i = 0; i < batch * length; ++i) {
                        ids.data<int64_t>()[i] = int64_t(i % 4);
                        positions.data<int64_t>()[i] = int64_t(i % length);
                        mask.data<int64_t>()[i] = 1;
                        for (size_t d = 0; d < 2; ++d)
                            embeddings.data<float>()[i * 2 + d] = float((i % 4) * 2 + d);
                    }
                    std::fill_n(beams.data<int32_t>(), batch, 0);
                    request.set_tensor(mode == AdaptToGenAI::InputMode::IDS_TO_LOGITS ? "input_ids" : "inputs_embeds",
                                       mode == AdaptToGenAI::InputMode::IDS_TO_LOGITS ? ids : embeddings);
                    request.set_tensor("position_ids", positions);
                    request.set_tensor("attention_mask", mask);
                    request.set_tensor("beam_idx", beams);
                    request.infer();
                    auto output = request.get_tensor("decoder_features");
                    ASSERT_EQ(output.get_shape(), (ov::Shape{batch, length, 2}));
                    for (size_t i = 0; i < output.get_size(); ++i)
                        EXPECT_EQ(output.data<float>()[i], 2.f * embeddings.data<float>()[i]);
                    auto secondary = request.get_tensor("decoder_summary");
                    ASSERT_EQ(secondary.get_shape(), output.get_shape());
                    for (size_t i = 0; i < secondary.get_size(); ++i)
                        EXPECT_EQ(secondary.data<float>()[i], 3.f * embeddings.data<float>()[i]);
                }
            }
        }
    }
}

TEST(GGUFAdaptToGenAI, InvalidSequenceContractsRejectBeforeRewiring) {
    for (const bool missing : {false, true}) {
        auto model = build_minimal_gguf_model().model;
        auto features = v0::Constant::create(ov::element::f32, {2, 2}, {1.f});
        ov::frontend::gguf::name_output(features, "decoder_features");
        model->add_results({std::make_shared<v0::Result>(features)});
        ov::frontend::gguf::ModelContract contract;
        contract.sequence_outputs = {missing ? "missing_features" : "decoder_features"};
        ov::frontend::gguf::write_model_contract(model, contract);
        const auto parameters = model->get_parameters();
        const auto results = model->get_results();
        EXPECT_THROW(AdaptToGenAI().run_on_model(model), ov::Exception);
        EXPECT_EQ(model->get_parameters(), parameters);
        EXPECT_EQ(model->get_results(), results);
    }
    auto model = build_minimal_gguf_model().model;
    model->get_rt_info()["gguf_architecture"] = std::string("lfm3");
    ov::frontend::gguf::write_model_contract(model, {});
    EXPECT_TRUE(ov::frontend::gguf::read_model_contract(ov_gguf_test::reload_ir_model(model)).sequence_outputs.empty());
    model->get_rt_info()["gguf_model_contract"].as<ov::AnyMap>()["sequence_outputs"] =
        std::vector<std::string>{"duplicate", "duplicate"};
    EXPECT_THROW(AdaptToGenAI().run_on_model(model), ov::Exception);
}

class DefaultContractModelDecoder : public SingleOpDecoder {
public:
    explicit DefaultContractModelDecoder(bool with_context)
        : SingleOpDecoder("GGML_OP_NONE", {}, {}, {"supplied_logits", ov::element::f32, {1, 1, -1, 1}}, {}) {
        auto native = build_minimal_gguf_model();
        auto axes = v0::Constant::create(ov::element::i64, {4}, {0, 1, 2, 3});
        auto positions = std::make_shared<v0::Convert>(find_parameter(native.model, "inp_pos"), ov::element::f32);
        auto position_sum = std::make_shared<v1::ReduceSum>(positions, axes, true);
        auto allowed = std::make_shared<v1::Equal>(find_parameter(native.model, "self_kq_mask"),
                                                   v0::Constant::create(ov::element::f32, {}, {0.f}));
        auto mask_sum =
            std::make_shared<v1::ReduceSum>(std::make_shared<v0::Convert>(allowed, ov::element::f32), axes, true);
        auto dependency = std::make_shared<v1::Multiply>(std::make_shared<v1::Add>(position_sum, mask_sum),
                                                         v0::Constant::create(ov::element::f32, {}, {0.f}));
        auto beams = std::make_shared<v1::ReduceSum>(find_parameter(native.model, "beam_idx"),
                                                     v0::Constant::create(ov::element::i64, {1}, {0}),
                                                     false);
        auto beam_value = std::make_shared<v0::Convert>(beams, ov::element::f32);
        std::shared_ptr<ov::Node> output = std::make_shared<v1::Add>(
            std::make_shared<v1::Add>(native.model->get_results().front()->input_value(0), dependency),
            beam_value);
        if (with_context) {
            auto context = ov::test::utils::make_param(ov::element::f32, {1, 1, 1, 1}, "dspark_ctx_feat");
            native.model->add_parameters({context});
            output = std::make_shared<v1::Add>(output, context);
        }
        for (const auto& parameter : native.model->get_parameters())
            m_scope_inputs.emplace(parameter->get_friendly_name(), parameter);
        m_scope_inputs.emplace("supplied_logits", output);
    }
    const std::map<std::string, std::shared_ptr<ov::Node>>& get_model_inputs() const override {
        return m_scope_inputs;
    }
    void visit_subgraph(std::function<void(std::shared_ptr<ov::frontend::gguf::GgufDecoder>)>) const override {}

protected:
    void add_sequence_output(bool rank_three) {
        std::shared_ptr<ov::Node> features =
            std::make_shared<v1::Multiply>(m_scope_inputs.at("supplied_logits"),
                                           v0::Constant::create(ov::element::f32, {}, {2.f}));
        if (rank_three)
            features = std::make_shared<v0::Squeeze>(features, v0::Constant::create(ov::element::i64, {1}, {0}));
        m_scope_inputs.emplace("decoder_features", features);
    }

private:
    std::map<std::string, std::shared_ptr<ov::Node>> m_scope_inputs;
};

class SequenceOutputModelDecoder : public DefaultContractModelDecoder {
public:
    explicit SequenceOutputModelDecoder(bool rank_three) : DefaultContractModelDecoder(false) {
        add_sequence_output(rank_three);
    }
    std::vector<std::string> get_model_output_names() const override {
        return {"supplied_logits", "decoder_features"};
    }
    ov::frontend::gguf::ModelContract get_model_contract() const override {
        ov::frontend::gguf::ModelContract contract;
        contract.sequence_outputs = {"decoder_features"};
        return contract;
    }
};

TEST(GGUFAdaptToGenAI, SuppliedDecoderSequenceOutputsSupportResultNamesAndIR) {
    using namespace ov::frontend::gguf;
    for (const bool rank_three : {false, true}) {
        auto decoder = std::make_shared<SequenceOutputModelDecoder>(rank_three);
        FrontEnd frontend;
        auto converted = frontend.convert(frontend.load(std::shared_ptr<GgufDecoder>(decoder)));
        ASSERT_EQ(converted->get_results().back()->get_friendly_name(), "decoder_features");
        ASSERT_TRUE(converted->get_results().back()->input_value(0).get_names().empty());
        const auto shape = converted->get_results().back()->input_value(0).get_partial_shape();
        const auto width = static_cast<size_t>(shape[shape.rank().get_length() - 1].get_length());
        for (const bool reload : {false, true}) {
            for (const bool alias : {false, true}) {
                SCOPED_TRACE("rank=" + std::to_string(rank_three ? 3 : 4) + " reload=" + std::to_string(reload) +
                             " alias=" + std::to_string(alias));
                auto model = reload ? ov_gguf_test::reload_ir_model(converted) : converted->clone();
                if (alias)
                    model->get_results().back()->output(0).set_names({"existing_alias"});
                bool adapted = false;
                ASSERT_NO_THROW(adapted = AdaptToGenAI().run_on_model(model));
                ASSERT_TRUE(adapted);
                EXPECT_EQ(model->output(0).get_any_name(), "logits");
                EXPECT_EQ(model->output("decoder_features").get_partial_shape().rank(), 3);
                if (alias) {
                    EXPECT_EQ(model->output("existing_alias"), model->output("decoder_features"));
                }
                auto restored = ov_gguf_test::reload_ir_model(model);
                auto request = ov::Core{}.compile_model(restored, "CPU").create_infer_request();
                for (const size_t length : {3, 1}) {
                    for (const auto& [name, tensor] : make_genai_inputs(length))
                        request.set_tensor(name, tensor);
                    request.infer();
                    auto features = request.get_tensor("decoder_features");
                    auto logits = request.get_tensor("logits");
                    ASSERT_EQ(features.get_shape(), (ov::Shape{1, length, width}));
                    ASSERT_EQ(features.get_shape(), logits.get_shape());
                    for (size_t i = 0; i < features.get_size(); ++i) {
                        ASSERT_TRUE(std::isfinite(logits.data<float>()[i]));
                        EXPECT_EQ(features.data<float>()[i], 2.f * logits.data<float>()[i]);
                    }
                }
            }
        }
        FrontEnd genai;
        genai.add_extension(std::make_shared<GenAIExtension>());
        auto adapted = genai.convert(genai.load(std::shared_ptr<GgufDecoder>(decoder)));
        EXPECT_EQ(adapted->output("decoder_features").get_partial_shape().rank(), 3);
    }
}

TEST(GGUFAdaptToGenAI, SuppliedDecoderDefaultCapabilityResolvesBeforeSerialization) {
    for (const bool with_context : {false, true}) {
        SCOPED_TRACE(with_context);
        const std::shared_ptr<ov::frontend::gguf::GgufDecoder> decoder =
            std::make_shared<DefaultContractModelDecoder>(with_context);
        EXPECT_FALSE(decoder->get_model_contract().supports_genai_adaptation.has_value());
        ov::frontend::gguf::FrontEnd frontend;
        auto converted = frontend.convert(frontend.load(decoder));
        EXPECT_EQ(converted->get_rt_info<std::string>({"gguf_model_contract", "supports_genai_adaptation"}),
                  with_context ? "false" : "true");
        if (with_context) {
            ov::frontend::gguf::FrontEnd genai;
            genai.add_extension(std::make_shared<ov::frontend::gguf::GenAIExtension>());
            EXPECT_THROW(genai.convert(genai.load(decoder)), ov::Exception);
        }
        for (const auto& source : {converted, ov_gguf_test::reload_ir_model(converted)}) {
            EXPECT_EQ(ov::frontend::gguf::read_model_contract(source).supports_genai_adaptation,
                      std::optional<bool>{!with_context});
            const auto parameters = source->get_parameters();
            const auto results = source->get_results();
            EXPECT_EQ(AdaptToGenAI().run_on_model(source), !with_context);
            if (with_context) {
                EXPECT_EQ(source->get_parameters(), parameters);
                EXPECT_EQ(source->get_results(), results);
                EXPECT_NE(find_parameter(source, "dspark_ctx_feat"), nullptr);
            }
        }
        auto explicit_contract = ov::frontend::gguf::read_model_contract(converted);
        explicit_contract.supports_genai_adaptation = true;
        ov::frontend::gguf::write_model_contract(converted, explicit_contract);
        EXPECT_EQ(
            ov::frontend::gguf::read_model_contract(ov_gguf_test::reload_ir_model(converted)).supports_genai_adaptation,
            std::optional<bool>{true});
    }
}

TEST(GGUFAdaptToGenAI, UnsupportedAdaptationUsesDeclaredCapabilityBeforeAndAfterReload) {
    auto model = build_minimal_gguf_model().model;
    ov::frontend::gguf::ModelContract contract;
    contract.supports_genai_adaptation = false;
    model->get_rt_info()["gguf_architecture"] = std::string("custom-unsupported-decoder");
    ov::frontend::gguf::write_model_contract(model, contract);
    for (const auto& source : {model, ov_gguf_test::reload_ir_model(model)}) {
        const auto parameters = source->get_parameters();
        const auto results = source->get_results();
        EXPECT_FALSE(AdaptToGenAI().run_on_model(source));
        EXPECT_EQ(source->get_parameters(), parameters);
        EXPECT_EQ(source->get_results(), results);
    }
    auto legacy = build_minimal_gguf_model().model;
    legacy->add_parameters({ov::test::utils::make_param(ov::element::f32, {1}, "dspark_ctx_feat")});
    EXPECT_FALSE(AdaptToGenAI().run_on_model(ov_gguf_test::reload_ir_model(legacy)));

    auto aliased = build_minimal_gguf_model().model;
    auto context = ov::test::utils::make_param(ov::element::f32, {1}, "renamed_context");
    context->output(0).set_names({"dspark_ctx_feat"});
    aliased->add_parameters({context});
    EXPECT_FALSE(ov::frontend::gguf::read_model_contract(aliased).supports_genai_adaptation.value());
    EXPECT_FALSE(AdaptToGenAI().run_on_model(ov_gguf_test::reload_ir_model(aliased)));
}

TEST(GGUFAdaptToGenAI, ModelContractSurvivesIRReloadBeforeAdaptation) {
    for (const auto batchable : std::vector<std::optional<bool>>{std::nullopt, false, true}) {
        auto model = build_attention_gguf_model(8, 4);
        ov::frontend::gguf::ModelContract contract;
        contract.image_attention = ImageAttentionMode::SLIDING_ONLY;
        contract.batchable_recurrent = batchable;
        ov::frontend::gguf::write_model_contract(model, contract);
        for (const auto& node : model->get_ops())
            node->get_rt_info().clear();
        std::stringstream xml, weights;
        ov::pass::Serialize(xml, weights).run_on_model(model);
        const auto bytes = weights.str();
        ov::Tensor constants(ov::element::u8, {bytes.size()});
        if (!bytes.empty())
            std::memcpy(constants.data(), bytes.data(), bytes.size());
        auto restored = ov::Core{}.read_model(xml.str(), constants);
        const auto restored_contract = ov::frontend::gguf::read_model_contract(restored);
        EXPECT_EQ(restored_contract.image_attention, ImageAttentionMode::SLIDING_ONLY);
        EXPECT_EQ(restored_contract.batchable_recurrent, batchable);
        ASSERT_TRUE(AdaptToGenAI(AdaptToGenAI::InputMode::IDS_TO_LOGITS).run_on_model(restored));
        EXPECT_NE(find_parameter(restored, "input_ids"), nullptr);
    }
}

TEST(GGUFAdaptToGenAI, LegacyRecurrentContractSurvivesIRReloadBeforeAdaptation) {
    for (const std::string architecture : {"lfm2", "lfm2moe", "qwen35", "custom-recurrent-decoder"}) {
        SCOPED_TRACE(architecture);
        auto model = build_minimal_gguf_model().model;
        model->get_rt_info()["gguf_architecture"] = architecture;
        model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()] = std::vector<std::string>{};
        auto restored = ov_gguf_test::reload_ir_model(model);
        ASSERT_FALSE(restored->has_rt_info({"gguf_model_contract"}));
        ASSERT_EQ(restored->get_rt_info<std::string>({"gguf_architecture"}), architecture);
        const bool batchable = architecture == "lfm2" || architecture == "lfm2moe";
        EXPECT_EQ(ov::frontend::gguf::read_model_contract(restored).batchable_recurrent,
                  batchable ? std::optional<bool>{true} : std::nullopt);
        ASSERT_TRUE(AdaptToGenAI().run_on_model(restored));
        EXPECT_EQ(restored->input("input_ids").get_partial_shape()[0],
                  batchable ? ov::Dimension::dynamic() : ov::Dimension{1});
    }
}

class GGUFAdaptToGenAILegacyImageContract
    : public testing::TestWithParam<std::tuple<std::string, int64_t, ImageAttentionMode>> {};

TEST_P(GGUFAdaptToGenAILegacyImageContract, ReloadsOldSchemaAndKeepsGlobalAndSlidingMasks) {
    const auto& [architecture, hidden, mode] = GetParam();
    auto m = build_minimal_gguf_model(4, hidden);
    const auto lookup = m.embd->get_input_node_shared_ptr(0);
    const auto table = lookup->get_input_node_shared_ptr(0);
    table->set_friendly_name("token_embd.weight");
    m.model->get_rt_info()["gguf_architecture"] = architecture;
    m.model->get_rt_info()[ov::frontend::gguf::pass::gguf_swa_window_key()] = int64_t{1};
    auto global_mask = find_parameter(m.model, "self_kq_mask");
    auto sliding_mask =
        ov::test::utils::make_param(ov::element::f32, ov::PartialShape{1, 1, -1, -1}, "self_kq_mask_swa");
    m.model->add_parameters({sliding_mask});
    add_probe_result(m.model, global_mask, "test_probe_global_mask");
    add_probe_result(m.model, sliding_mask, "test_probe_sliding_mask");
    auto restored = ov_gguf_test::reload_ir_model(m.model);
    ASSERT_FALSE(restored->has_rt_info({"gguf_model_contract"}));
    ASSERT_EQ(restored->get_rt_info<std::string>({"gguf_architecture"}), architecture);
    for (const auto& node : restored->get_ops())
        ASSERT_EQ(node->get_rt_info().count("gguf.token_embedding"), 0);
    EXPECT_EQ(ov::frontend::gguf::read_model_contract(restored, hidden).image_attention, mode);
    AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(adapter.run_on_model(restored));
    name_probe_outputs(restored);
    ASSERT_NE(adapter.get_embedding_model(), nullptr);
    ASSERT_EQ(find_parameter(restored, "input_ids"), nullptr);
    EXPECT_EQ(restored->input("inputs_embeds").get_partial_shape(), (ov::PartialShape{-1, -1, hidden}));
    EXPECT_EQ(find_parameter(restored, "token_type_ids") == nullptr, mode == ImageAttentionMode::CAUSAL);
    auto inputs = make_genai_inputs(3);
    inputs.erase("input_ids");
    ov::Tensor embeddings(ov::element::f32, {1, 3, static_cast<size_t>(hidden)});
    std::fill_n(embeddings.data<float>(), embeddings.get_size(), 0.f);
    inputs.emplace("inputs_embeds", embeddings);
    if (mode != ImageAttentionMode::CAUSAL) {
        ov::Tensor token_types(ov::element::i64, {1, 3});
        const std::vector<int64_t> types{1, 1, 0};
        std::copy(types.begin(), types.end(), token_types.data<int64_t>());
        inputs.emplace("token_type_ids", token_types);
    }
    ov::Core core;
    auto request = core.compile_model(restored, "CPU").create_infer_request();
    for (const auto& [name, tensor] : inputs)
        request.set_tensor(name, tensor);
    request.infer();
    for (size_t layer = 0; layer < 2; ++layer) {
        const auto mask = request.get_tensor(layer == 0 ? "test_probe_global_mask" : "test_probe_sliding_mask");
        ASSERT_EQ(mask.get_shape(), (ov::Shape{1, 1, 3, 3}));
        expect_mask(mask.data<const float>(), 3, 3, [&, mode = mode](size_t q, size_t k) {
            const bool image_attention = mode == ImageAttentionMode::GLOBAL_AND_SLIDING ||
                                         (layer == 1 && mode == ImageAttentionMode::SLIDING_ONLY);
            return (k <= q && (layer == 0 || k + 1 > q)) || (image_attention && q < 2 && k < 2);
        });
    }
}

INSTANTIATE_TEST_SUITE_P(
    ArchitectureAndWidth,
    GGUFAdaptToGenAILegacyImageContract,
    testing::Values(std::make_tuple(std::string{"gemma3"}, int64_t{32}, ImageAttentionMode::GLOBAL_AND_SLIDING),
                    std::make_tuple(std::string{"gemma3"}, int64_t{1536}, ImageAttentionMode::GLOBAL_AND_SLIDING),
                    std::make_tuple(std::string{"gemma3"}, int64_t{2560}, ImageAttentionMode::GLOBAL_AND_SLIDING),
                    std::make_tuple(std::string{"gemma4"}, int64_t{32}, ImageAttentionMode::SLIDING_ONLY),
                    std::make_tuple(std::string{"gemma4"}, int64_t{1536}, ImageAttentionMode::CAUSAL),
                    std::make_tuple(std::string{"gemma4"}, int64_t{2560}, ImageAttentionMode::CAUSAL),
                    std::make_tuple(std::string{"gemma4"}, int64_t{3072}, ImageAttentionMode::SLIDING_ONLY)));

TEST(GGUFAdaptToGenAI, ExplicitPartialContractPreventsLegacyRecurrentFallbackAfterIRReload) {
    const std::vector<ov::AnyMap> contracts{ov::AnyMap{},
                                            ov::AnyMap{{"batchable_recurrent", std::string{"auto"}}},
                                            ov::AnyMap{{"batchable_recurrent", std::string{"false"}}},
                                            ov::AnyMap{{"image_attention", std::string{"global_and_sliding"}}}};
    for (const std::string architecture : {"lfm2", "lfm2moe"}) {
        for (const auto& contract : contracts) {
            SCOPED_TRACE(architecture);
            auto model = build_minimal_gguf_model().model;
            model->get_rt_info()["gguf_architecture"] = architecture;
            model->get_rt_info()["gguf_model_contract"] = contract;
            model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()] = std::vector<std::string>{};
            auto restored = ov_gguf_test::reload_ir_model(model);
            ASSERT_TRUE(restored->has_rt_info({"gguf_model_contract"}));
            EXPECT_NE(ov::frontend::gguf::read_model_contract(restored).batchable_recurrent, std::optional<bool>{true});
            ASSERT_TRUE(AdaptToGenAI().run_on_model(restored));
            EXPECT_EQ(restored->input("input_ids").get_partial_shape()[0], ov::Dimension{1});
        }
    }
}

TEST(GGUFAdaptToGenAI, ExplicitPartialContractPreventsLegacyImageFallbackAfterIRReload) {
    const std::vector<ov::AnyMap> contracts{ov::AnyMap{},
                                            ov::AnyMap{{"batchable_recurrent", std::string{"true"}}},
                                            ov::AnyMap{{"image_attention", std::string{"causal"}}}};
    for (const std::string architecture : {"gemma3", "gemma4"}) {
        for (const auto& contract : contracts) {
            SCOPED_TRACE(architecture);
            auto m = build_minimal_gguf_model(4, 32);
            const auto lookup = m.embd->get_input_node_shared_ptr(0);
            const auto table = lookup->get_input_node_shared_ptr(0);
            table->set_friendly_name("token_embd.weight");
            m.model->get_rt_info()["gguf_architecture"] = architecture;
            m.model->get_rt_info()["gguf_model_contract"] = contract;
            auto restored = ov_gguf_test::reload_ir_model(m.model);
            ASSERT_TRUE(restored->has_rt_info({"gguf_model_contract"}));
            EXPECT_EQ(ov::frontend::gguf::read_model_contract(restored, 32).image_attention,
                      ImageAttentionMode::CAUSAL);
            ASSERT_TRUE(AdaptToGenAI(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS).run_on_model(restored));
            EXPECT_EQ(find_parameter(restored, "token_type_ids"), nullptr);
        }
    }
}

static MinimalGgufModel build_scaled_legacy_gguf_model(const std::string& architecture, bool per_layer) {
    auto m = build_minimal_gguf_model(4, 4);
    const auto squeeze_axes = v0::Constant::create(ov::element::i64, {2}, {0, 1});
    const auto lookup = m.embd->get_input_node_shared_ptr(0);
    const auto original_table = ov::as_type_ptr<v0::Constant>(lookup->get_input_node_shared_ptr(0));
    const auto values = original_table->cast_vector<float>();
    const auto table = v0::Constant::create(ov::element::f32, {1, 1, 4, 4}, values);
    table->set_friendly_name("Constant_legacy_token_embd.weight");
    const auto squeezed_table = std::make_shared<v0::Squeeze>(table, squeeze_axes);
    lookup->input(0).replace_source_output(squeezed_table);
    m.embd->set_friendly_name("Unsqueeze_legacy_lookup");
    m.embd->get_rt_info().erase("gguf.token_embedding");
    const auto converted = std::make_shared<v0::Convert>(m.embd, ov::element::f32);
    converted->set_friendly_name("Convert_legacy_embd");
    const auto scale = v0::Constant::create(ov::element::f32, {}, {2.f});
    const auto scaled = std::make_shared<v1::Multiply>(converted, scale);
    scaled->set_friendly_name("Multiply_legacy_embd_scaled");
    scaled->get_rt_info()["gguf.token_embedding"] = true;
    const auto logits = m.model->get_results().front()->get_input_node_shared_ptr(0);
    logits->input(0).replace_source_output(scaled);
    if (per_layer) {
        std::vector<float> per_layer_values(24);
        std::iota(per_layer_values.begin(), per_layer_values.end(), 100.f);
        const auto pe_table = v0::Constant::create(ov::element::f32, {1, 1, 4, 6}, per_layer_values);
        pe_table->set_friendly_name("Constant_legacy_per_layer_token_embd.weight");
        const auto pe_table_squeezed = std::make_shared<v0::Squeeze>(pe_table, squeeze_axes);
        const auto indices = std::make_shared<v0::Squeeze>(m.inp_tokens, squeeze_axes);
        const auto axis0 = v0::Constant::create(ov::element::i64, {1}, {0});
        const auto gathered = std::make_shared<v8::Gather>(pe_table_squeezed, indices, axis0);
        m.pe_tok = std::make_shared<v0::Unsqueeze>(gathered, axis0);
        m.pe_tok->set_friendly_name("Unsqueeze_legacy_pe_tok_lookup");
        const auto pe_converted = std::make_shared<v0::Convert>(m.pe_tok, ov::element::f32);
        pe_converted->set_friendly_name("Convert_legacy_pe_tok_flat");
        const auto per_layer_scale = std::sqrt(2.f);
        const auto pe_scale = v0::Constant::create(ov::element::f32, {}, {per_layer_scale});
        const auto pe_scaled = std::make_shared<v1::Multiply>(pe_converted, pe_scale);
        pe_scaled->set_friendly_name("Multiply_legacy_pe_tok_flat_scaled");
        pe_scaled->get_rt_info()["gguf.per_layer_token_embedding"] = int64_t{3};
        const auto split_shape = v0::Constant::create(ov::element::i64, {4}, {0, -1, 3, 2});
        const auto split = std::make_shared<v1::Reshape>(pe_scaled, split_shape, true);
        split->set_friendly_name("Reshape_legacy_pe_tok_split");
        const auto transpose_axes = v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3});
        const auto layer_major = std::make_shared<v1::Transpose>(split, transpose_axes);
        layer_major->set_friendly_name("Transpose_legacy_pe_tok");
        const auto reduce_axes = v0::Constant::create(ov::element::i64, {2}, {1, 3});
        const auto pe_sum = std::make_shared<v1::ReduceSum>(layer_major, reduce_axes, true);
        const auto combined = std::make_shared<v1::Add>(logits, pe_sum);
        m.model->get_results().front()->input(0).replace_source_output(combined);
    }
    m.model->get_rt_info()["gguf_architecture"] = architecture;
    m.model->validate_nodes_and_infer_types();
    return m;
}

class GGUFAdaptToGenAILegacyScaledEmbedding : public testing::TestWithParam<std::pair<std::string, bool>> {};

TEST_P(GGUFAdaptToGenAILegacyScaledEmbedding, ReloadPreservesTokenScalingAndInjectedMediaValues) {
    const auto& [architecture, per_layer] = GetParam();
    auto m = build_scaled_legacy_gguf_model(architecture, per_layer);
    auto restored = ov_gguf_test::reload_ir_model(m.model);
    ASSERT_FALSE(restored->has_rt_info({"gguf_model_contract"}));
    for (const auto& node : restored->get_ops()) {
        ASSERT_EQ(node->get_rt_info().count("gguf.token_embedding"), 0);
        ASSERT_EQ(node->get_rt_info().count("gguf.per_layer_token_embedding"), 0);
    }
    auto inputs = make_genai_inputs(3);
    const std::map<std::string, ov::Tensor> lookup_inputs{{"input_ids", inputs.at("input_ids")}};
    for (const auto& model : {m.model, restored}) {
        AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
        ASSERT_TRUE(adapter.run_on_model(model));
        ASSERT_EQ(find_parameter(model, "input_ids"), nullptr);
        const auto embedding_model = adapter.get_embedding_model();
        ASSERT_NE(embedding_model, nullptr);
        const auto embeddings = run_on_cpu(embedding_model, lookup_inputs);
        ASSERT_EQ(embeddings.get_shape(), (ov::Shape{1, 3, 4}));
        for (size_t i = 0; i < embeddings.get_size(); ++i)
            EXPECT_FLOAT_EQ(embeddings.data<const float>()[i], 2.f * static_cast<float>(i));
        if (per_layer) {
            EXPECT_EQ(model->input("per_layer_inputs").get_partial_shape(), (ov::PartialShape{-1, -1, 3, 2}));
            const auto per_layer_model = adapter.get_per_layer_embedding_model();
            ASSERT_NE(per_layer_model, nullptr);
            const auto per_layer_embeddings = run_on_cpu(per_layer_model, lookup_inputs);
            ASSERT_EQ(per_layer_embeddings.get_shape(), (ov::Shape{1, 3, 3, 2}));
            for (size_t i = 0; i < per_layer_embeddings.get_size(); ++i)
                EXPECT_NEAR(per_layer_embeddings.data<const float>()[i],
                            std::sqrt(2.f) * (100.f + static_cast<float>(i)),
                            1e-4f);
        }
        auto decoder_inputs = inputs;
        decoder_inputs.erase("input_ids");
        ov::Tensor injected(ov::element::f32, {1, 3, 4});
        std::fill_n(injected.data<float>(), injected.get_size(), 7.f);
        decoder_inputs.emplace("inputs_embeds", injected);
        ov::Tensor token_types(ov::element::i64, {1, 3});
        std::fill_n(token_types.data<int64_t>(), token_types.get_size(), 1);
        decoder_inputs.emplace("token_type_ids", token_types);
        if (per_layer) {
            ov::Tensor injected_per_layer(ov::element::f32, {1, 3, 3, 2});
            std::fill_n(injected_per_layer.data<float>(), injected_per_layer.get_size(), 11.f);
            decoder_inputs.emplace("per_layer_inputs", injected_per_layer);
        }
        const auto actual = run_on_cpu(model, decoder_inputs);
        ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 3, 1}));
        for (size_t i = 0; i < actual.get_size(); ++i)
            EXPECT_FLOAT_EQ(actual.data<const float>()[i], 28.f + (per_layer ? 66.f : 0.f));
    }
}

INSTANTIATE_TEST_SUITE_P(NativeBoundary,
                         GGUFAdaptToGenAILegacyScaledEmbedding,
                         testing::Values(std::make_pair(std::string{"gemma3"}, false),
                                         std::make_pair(std::string{"gemma4"}, true)));

TEST(GGUFAdaptToGenAI, LegacyBoundaryFallbackKeepsExplicitMarkersAuthoritative) {
    auto m = build_scaled_legacy_gguf_model("gemma4", true);
    for (const auto& node : m.model->get_ops()) {
        node->get_rt_info().erase("gguf.token_embedding");
        node->get_rt_info().erase("gguf.per_layer_token_embedding");
    }
    m.embd->get_rt_info()["gguf.token_embedding"] = true;
    m.pe_tok->get_rt_info()["gguf.per_layer_token_embedding"] = int64_t{3};
    AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(adapter.run_on_model(m.model));
    const auto embedding_model = adapter.get_embedding_model();
    auto inputs = make_genai_inputs(3);
    const std::map<std::string, ov::Tensor> lookup_inputs{{"input_ids", inputs.at("input_ids")}};
    const auto embeddings = run_on_cpu(embedding_model, lookup_inputs);
    for (size_t i = 0; i < embeddings.get_size(); ++i)
        EXPECT_FLOAT_EQ(embeddings.data<const float>()[i], static_cast<float>(i));
    const auto per_layer_model = adapter.get_per_layer_embedding_model();
    ASSERT_NE(per_layer_model, nullptr);
    const auto per_layer_embeddings = run_on_cpu(per_layer_model, lookup_inputs);
    for (size_t i = 0; i < per_layer_embeddings.get_size(); ++i)
        EXPECT_FLOAT_EQ(per_layer_embeddings.data<const float>()[i], 100.f + static_cast<float>(i));
}

class GGUFAdaptToGenAILegacyHadamardEmbedding
    : public testing::TestWithParam<std::tuple<bool, ov::element::Type, bool>> {};

TEST_P(GGUFAdaptToGenAILegacyHadamardEmbedding, ReloadExtractsCompleteInverseGetRowsEndpoint) {
    const auto& [signed_transform, weight_type, matrix_endpoint] = GetParam();
    auto m = build_minimal_gguf_model(4, 4);
    std::vector<float> latent_values(16);
    std::iota(latent_values.begin(), latent_values.end(), 1.f);
    const auto table = v0::Constant::create(weight_type, {1, 1, 4, 4}, latent_values);
    table->set_friendly_name("Constant_native_token_embd.weight");
    const std::vector<TensorDesc> input_descriptions{{"token_embd.weight", weight_type, {1, 1, 4, 4}},
                                                     {"inp_tokens", ov::element::i32, {1, 1, 1, -1}}};
    const std::vector<TensorDesc> extra_inputs;
    const TensorDesc output_description{"embd", ov::element::f32, {1, 1, -1, 4}};
    std::map<std::string, ov::Any> attributes{{"hadamard_block", int64_t{4}}, {"hadamard_inverse", true}};
    if (signed_transform) {
        ov::Tensor signs(ov::element::f32, {4});
        const std::vector<float> sign_values{-1.f, 1.f, -1.f, 1.f};
        std::copy(sign_values.begin(), sign_values.end(), signs.data<float>());
        attributes.emplace("hadamard_signs", signs);
    }
    const auto decoder = std::make_shared<SingleOpDecoder>("GGML_OP_GET_ROWS",
                                                           input_descriptions,
                                                           extra_inputs,
                                                           output_description,
                                                           attributes);
    auto tensor_map = std::make_shared<ov::frontend::gguf::TensorMap>();
    (*tensor_map)["token_embd.weight"] = table;
    (*tensor_map)["inp_tokens"] = m.inp_tokens;
    const ov::frontend::gguf::NodeContext context(decoder, tensor_map);
    const auto translated = ov::frontend::gguf::op::translate_get_rows(context);
    ASSERT_EQ(translated.size(), 1);
    auto endpoint = translated.front().get_node_shared_ptr();
    if (matrix_endpoint) {
        endpoint->set_friendly_name("inverse_embedding");
        const auto identity =
            v0::Constant::create(ov::element::f32, {4, 4}, {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1});
        const auto matrix = std::make_shared<v0::MatMul>(endpoint, identity, false, false);
        matrix->set_friendly_name("embd");
        endpoint = matrix;
    }
    endpoint->get_rt_info()["gguf.token_embedding"] = true;
    const auto logits = m.model->get_results().front()->get_input_node_shared_ptr(0);
    logits->input(0).replace_source_output(endpoint);
    m.model->get_rt_info()["gguf_architecture"] = std::string{"qwen35"};
    m.model->validate_nodes_and_infer_types();
    const auto restored = ov_gguf_test::reload_ir_model(m.model);
    for (const auto& node : restored->get_ops())
        ASSERT_EQ(node->get_rt_info().count("gguf.token_embedding"), 0);
    AdaptToGenAI direct_adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    AdaptToGenAI restored_adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    ASSERT_TRUE(direct_adapter.run_on_model(m.model));
    ASSERT_TRUE(restored_adapter.run_on_model(restored));
    auto inputs = make_genai_inputs(3);
    const std::map<std::string, ov::Tensor> lookup_inputs{{"input_ids", inputs.at("input_ids")}};
    const auto direct_embedding_model = direct_adapter.get_embedding_model();
    const auto restored_embedding_model = restored_adapter.get_embedding_model();
    ASSERT_NE(direct_embedding_model, nullptr);
    ASSERT_NE(restored_embedding_model, nullptr);
    const auto direct_embeddings = run_on_cpu(direct_embedding_model, lookup_inputs);
    const auto restored_embeddings = run_on_cpu(restored_embedding_model, lookup_inputs);
    ASSERT_EQ(direct_embeddings.get_shape(), (ov::Shape{1, 3, 4}));
    ASSERT_EQ(restored_embeddings.get_shape(), direct_embeddings.get_shape());
    float latent_difference = 0.f;
    for (size_t i = 0; i < direct_embeddings.get_size(); ++i) {
        EXPECT_NEAR(restored_embeddings.data<const float>()[i], direct_embeddings.data<const float>()[i], 1e-4f);
        latent_difference += std::abs(direct_embeddings.data<const float>()[i] - latent_values[i]);
    }
    EXPECT_GT(latent_difference, 1.f);
    inputs.erase("input_ids");
    ov::Tensor injected(ov::element::f32, {1, 3, 4});
    const std::vector<float> injected_values{7.f, 11.f, 13.f, 17.f};
    for (size_t i = 0; i < injected.get_size(); ++i)
        injected.data<float>()[i] = injected_values[i % 4];
    inputs.emplace("inputs_embeds", injected);
    for (const auto& model : {m.model, restored}) {
        EXPECT_EQ(find_parameter(model, "input_ids"), nullptr);
        const auto actual = run_on_cpu(model, inputs);
        ASSERT_EQ(actual.get_shape(), (ov::Shape{1, 3, 1}));
        for (size_t i = 0; i < actual.get_size(); ++i)
            EXPECT_FLOAT_EQ(actual.data<const float>()[i], 48.f);
    }
}

INSTANTIATE_TEST_SUITE_P(InverseSignsAndWeightType,
                         GGUFAdaptToGenAILegacyHadamardEmbedding,
                         testing::Combine(testing::Bool(),
                                          testing::Values(ov::element::f32, ov::element::f16),
                                          testing::Bool()));

TEST(GGUFAdaptToGenAI, LegacyCompleteEmbeddingEndpointRejectsSeparateBranches) {
    auto m = build_minimal_gguf_model();
    const auto lookup = m.embd->get_input_node_shared_ptr(0);
    const auto table = lookup->get_input_node_shared_ptr(0);
    table->set_friendly_name("token_embd.weight");
    const auto left = std::make_shared<v0::Convert>(m.embd, ov::element::f32);
    const auto right = std::make_shared<v0::Convert>(m.embd, ov::element::f32);
    left->set_friendly_name("Convert_left_embd");
    right->set_friendly_name("Convert_right_embd");
    const auto left_result = std::make_shared<v0::Result>(left);
    const auto right_result = std::make_shared<v0::Result>(right);
    m.model->add_results({left_result, right_result});
    const auto restored = ov_gguf_test::reload_ir_model(m.model);
    AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    EXPECT_THROW(adapter.run_on_model(restored), ov::Exception);
}

TEST(GGUFAdaptToGenAI, LegacyCompleteEmbeddingEndpointIgnoresPerLayerSuffix) {
    auto m = build_minimal_gguf_model();
    const auto lookup = m.embd->get_input_node_shared_ptr(0);
    const auto table = lookup->get_input_node_shared_ptr(0);
    table->set_friendly_name("token_embd.weight");
    const auto per_layer = std::make_shared<v0::Convert>(m.embd, ov::element::f32);
    per_layer->set_friendly_name("Convert_native_per_layer_embd");
    const auto result = std::make_shared<v0::Result>(per_layer);
    m.model->add_results({result});
    const auto restored = ov_gguf_test::reload_ir_model(m.model);
    const auto legacy = ov::frontend::gguf::resolve_legacy_embedding_boundaries(restored, true, false);
    ASSERT_NE(legacy.token, nullptr);
    EXPECT_EQ(legacy.token->get_friendly_name(), m.embd->get_friendly_name());
}

TEST(GGUFAdaptToGenAI, RecurrentBatchingUsesDeclaredContract) {
    for (const bool batchable : {false, true}) {
        auto model = build_minimal_gguf_model().model;
        model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()] = std::vector<std::string>{};
        model->get_rt_info()["gguf_architecture"] = std::string("custom-recurrent-decoder");
        ov::frontend::gguf::ModelContract contract;
        contract.batchable_recurrent = batchable;
        ov::frontend::gguf::write_model_contract(model, contract);
        ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
        EXPECT_EQ(model->input("input_ids").get_partial_shape()[0],
                  batchable ? ov::Dimension::dynamic() : ov::Dimension{1});
    }
}

TEST(GGUFAdaptToGenAI, ExplicitRecurrentContractOverridesGatedDeltaNetInference) {
    for (const auto batchable : std::vector<std::optional<bool>>{std::nullopt, false, true}) {
        auto model = build_minimal_gguf_model().model;
        const auto data = v0::Constant::create(ov::element::f32, {1, 1, 1, 1}, {1.f});
        const auto gate = v0::Constant::create(ov::element::f32, {1, 1, 1}, {1.f});
        const auto gdn = std::make_shared<ov::op::internal::GatedDeltaNet>(data, data, data, data, gate, gate);
        const auto axes = v0::Constant::create(ov::element::i64, {4}, {0, 1, 2, 3});
        const auto sum = std::make_shared<v1::ReduceSum>(gdn->output(0), axes, false);
        const auto result = model->get_results().front();
        const auto combined = std::make_shared<v1::Add>(result->input_value(0), sum);
        result->input(0).replace_source_output(combined);
        model->get_rt_info()[ov::frontend::gguf::pass::gguf_recurrent_states_key()] = std::vector<std::string>{};
        ov::frontend::gguf::ModelContract contract;
        contract.batchable_recurrent = batchable;
        ov::frontend::gguf::write_model_contract(model, contract);
        EXPECT_EQ(ov::frontend::gguf::read_model_contract(model).batchable_recurrent, batchable);
        ASSERT_TRUE(AdaptToGenAI().run_on_model(model));
        EXPECT_EQ(model->input("input_ids").get_partial_shape()[0],
                  batchable.value_or(true) ? ov::Dimension::dynamic() : ov::Dimension{1});
    }
}

class GGUFAdaptToGenAIEmbeddingMode : public ::testing::TestWithParam<bool> {};

TEST_P(GGUFAdaptToGenAIEmbeddingMode, MatchesTokenModeAcrossCachedDecodeAndReset) {
    const bool per_layer = GetParam();
    auto original = build_attention_gguf_model(8, 4, per_layer);
    auto embedded = original->clone();
    AdaptToGenAI().run_on_model(original);
    AdaptToGenAI adapter(AdaptToGenAI::InputMode::EMBEDS_TO_LOGITS);
    adapter.run_on_model(embedded);
    ov::Core core;
    auto tokens =
        core.compile_model(original, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    auto values =
        core.compile_model(embedded, "CPU", ov::hint::inference_precision(ov::element::f32)).create_infer_request();
    auto lookup = core.compile_model(adapter.get_embedding_model(), "CPU").create_infer_request();
    ov::InferRequest per_layer_lookup;
    if (per_layer)
        per_layer_lookup = core.compile_model(adapter.get_per_layer_embedding_model(), "CPU").create_infer_request();
    for (int chat = 0; chat < 2; ++chat) {
        size_t past = 0;
        for (size_t length : {3, 1, 2}) {
            auto inputs = make_genai_inputs(length, past);
            lookup.set_tensor("input_ids", inputs.at("input_ids"));
            lookup.infer();
            for (const auto& entry : inputs) {
                tokens.set_tensor(entry.first, entry.second);
                if (entry.first != "input_ids")
                    values.set_tensor(entry.first, entry.second);
            }
            values.set_tensor("inputs_embeds", lookup.get_tensor("inputs_embeds"));
            if (per_layer) {
                per_layer_lookup.set_tensor("input_ids", inputs.at("input_ids"));
                per_layer_lookup.infer();
                values.set_tensor("per_layer_inputs", per_layer_lookup.get_tensor("per_layer_inputs"));
            }
            tokens.infer();
            values.infer();
            auto expected = tokens.get_output_tensor(), actual = values.get_output_tensor();
            ASSERT_EQ(actual.get_shape(), expected.get_shape());
            for (size_t i = 0; i < actual.get_size(); ++i)
                EXPECT_NEAR(actual.data<float>()[i], expected.data<float>()[i], 1e-5f);
            past += length;
        }
        tokens.reset_state();
        values.reset_state();
    }
}

INSTANTIATE_TEST_SUITE_P(PerLayerInputs, GGUFAdaptToGenAIEmbeddingMode, ::testing::Bool());
