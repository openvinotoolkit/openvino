// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "npuw_transformations/convert_sparse_attention_to_dense.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_npu/config/config.hpp"
#include "intel_npu/config/npuw.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/qsa_prepare.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/sparse_attention.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/topk.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/openvino.hpp"
#include "partitioning/online/compiler.hpp"

namespace {

// S == max_kv_len, so the number of key blocks is static.
constexpr size_t kBlock = 4;         // key_block_size
constexpr size_t kSeq = 16;          // static KV length == max_kv_len
constexpr size_t kBlocks = 4;        // kSeq / kBlock
constexpr size_t kPastCapacity = 5;  // > kBlocks, to exercise the state resize
constexpr size_t kHeadDim = 8;       // Di
constexpr size_t kRotDim = 4;        // Dr
constexpr size_t kIndexHeads = 2;    // Hi
constexpr size_t kQueryHeads = 2;    // H
constexpr size_t kKVHeads = 1;       // Hkv
constexpr size_t kAttnDim = 8;       // E
constexpr size_t kValDim = 6;        // Ev

// StatefulToStateless keeps the QSA variables unrecognized under
// "{input|output}_restored." + <past_variable_id> + <present_variable_id>.
std::string past_state_name(const std::string& kind) {
    return "input_restored.cache_params.past." + kind + ".0cache_params.present." + kind + ".0";
}

std::string present_state_name(const std::string& kind) {
    return "output_restored.cache_params.past." + kind + ".0cache_params.present." + kind + ".0";
}

// The chunk length and the disabled features shape the decomposed graph.
struct Scenario {
    int64_t seq_len = 16;  // L of the current chunk
    bool rope = true;
    int64_t token_budget = 16;  // 16 selects all 4 blocks, 8 only 2
};

std::shared_ptr<ov::op::v0::Parameter> find_param(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& p : model->get_parameters()) {
        if (p->get_output_tensor(0).get_names().count(name) > 0) {
            return p;
        }
    }
    return nullptr;
}

std::shared_ptr<ov::op::v0::Result> find_result(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& r : model->get_results()) {
        if (r->get_output_tensor(0).get_names().count(name) > 0) {
            return r;
        }
    }
    return nullptr;
}

std::shared_ptr<ov::Model> build_model(const Scenario& sc) {
    ov::ParameterVector params;
    const auto param = [&](const ov::PartialShape& shape, const std::string& name) {
        auto p = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        p->get_output_tensor(0).set_names({name});
        params.push_back(p);
        return p;
    };

    auto mask = param({1, kSeq}, "attention_mask");
    auto raw = param({1, sc.seq_len, kHeadDim}, "qsa/raw");
    auto past_blocks = param({1, kPastCapacity, kHeadDim}, past_state_name("block_index_key"));
    auto past_inc_raw = param({1, kBlock - 1, kHeadDim}, past_state_name("incomplete_index_key"));

    ov::Output<ov::Node> rope_cos, rope_sin, past_rope;
    if (sc.rope) {
        rope_cos = param({1, sc.seq_len, kRotDim}, "qsa/rope_cos")->output(0);
        rope_sin = param({1, sc.seq_len, kRotDim}, "qsa/rope_sin")->output(0);
        past_rope = param({1, 2 * kRotDim}, past_state_name("incomplete_index_rope"))->output(0);
    } else {
        // The rotation is disabled by empty constants, and the rope state does not exist
        const auto empty = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
        rope_cos = empty->output(0);
        rope_sin = empty->output(0);
        past_rope = empty->output(0);
    }
    auto k_norm = param({kHeadDim}, "qsa/k_norm");

    auto key_length =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{kSeq});
    auto prepare = std::make_shared<ov::op::v17::QSAPrepare>(raw->output(0),
                                                             past_blocks->output(0),
                                                             key_length->output(0),
                                                             rope_cos,
                                                             rope_sin,
                                                             k_norm->output(0),
                                                             past_inc_raw->output(0),
                                                             past_rope,
                                                             static_cast<int64_t>(kBlock),
                                                             1e-6f);

    auto index_query = param({1, kIndexHeads, sc.seq_len, kHeadDim}, "qsa/index_query");
    auto indexer = std::make_shared<ov::op::v17::SparseAttentionIndexer>(index_query->output(0),
                                                                         prepare->output(0),
                                                                         key_length->output(0),
                                                                         static_cast<int64_t>(kBlock),
                                                                         sc.token_budget,
                                                                         1);

    auto query = param({1, kQueryHeads, sc.seq_len, kAttnDim}, "qsa/query");
    auto key = param({1, kKVHeads, kSeq, kAttnDim}, "qsa/key");
    auto value = param({1, kKVHeads, kSeq, kValDim}, "qsa/value");
    auto attention = std::make_shared<ov::op::v17::SparseAttention>(query->output(0),
                                                                    key->output(0),
                                                                    value->output(0),
                                                                    indexer->output(0),
                                                                    indexer->output(1),
                                                                    static_cast<int64_t>(kBlock),
                                                                    1,
                                                                    true);
    attention->set_friendly_name("qsa/attention");

    const auto result_of = [&](const ov::Output<ov::Node>& out, const std::string& name) {
        auto res = std::make_shared<ov::op::v0::Result>(out);
        res->get_output_tensor(0).set_names({name});
        return res;
    };
    ov::ResultVector results{result_of(attention->output(0), "qsa/attention_out"),
                             result_of(indexer->output(0), "qsa/block_indices"),
                             result_of(indexer->output(1), "qsa/block_count"),
                             result_of(prepare->output(0), present_state_name("block_index_key")),
                             result_of(prepare->output(1), present_state_name("incomplete_index_key"))};
    if (sc.rope) {
        results.push_back(result_of(prepare->output(2), present_state_name("incomplete_index_rope")));
    }
    return std::make_shared<ov::Model>(results, params);
}

template <class T>
size_t count_nodes(const std::shared_ptr<ov::Model>& model) {
    size_t count = 0;
    for (const auto& node : model->get_ordered_ops()) {
        count += ov::is_type<T>(node) ? 1 : 0;
    }
    return count;
}

}  // namespace

TEST(NPUWConvertSparseAttentionToDense, DecomposesQSAPrepareStatesToLinearCache) {
    for (const bool rope : {true, false}) {
        SCOPED_TRACE(rope ? "rope" : "no rope");
        auto model = build_model(Scenario{16, rope, 16});
        EXPECT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));
        EXPECT_EQ(count_nodes<ov::op::v17::QSAPrepare>(model), 0u);

        for (const auto& kind : {"block_index_key", "incomplete_index_key", "incomplete_index_rope"}) {
            if (!rope && std::string(kind) == "incomplete_index_rope") {
                // the rope state does not exist when the rotation is disabled
                EXPECT_EQ(find_param(model, "cache_params.past.incomplete_index_rope.0"), nullptr);
                EXPECT_EQ(find_result(model, "cache_params.present.incomplete_index_rope.0"), nullptr);
                continue;
            }
            EXPECT_NE(find_param(model, "cache_params.past." + std::string(kind) + ".0"), nullptr) << kind;
            EXPECT_NE(find_result(model, "cache_params.present." + std::string(kind) + ".0"), nullptr) << kind;
        }
        const auto blocks = find_param(model, "cache_params.past.block_index_key.0");
        ASSERT_NE(blocks, nullptr);
        EXPECT_EQ(blocks->get_partial_shape(),
                  (ov::PartialShape{1, static_cast<ov::Dimension>(kBlocks), static_cast<ov::Dimension>(kHeadDim)}));
        const auto present = find_result(model, "cache_params.present.block_index_key.0");
        ASSERT_NE(present, nullptr);
        EXPECT_EQ(present->get_input_partial_shape(0),
                  (ov::PartialShape{1, static_cast<ov::Dimension>(kBlocks), static_cast<ov::Dimension>(kHeadDim)}));
    }
}

TEST(NPUWConvertSparseAttentionToDense, DecomposesIndexerToTopKSelection) {
    const Scenario sc{4, true, 8};  // a chunked step, 2 of the 4 blocks selected
    auto model = build_model(sc);
    EXPECT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));
    EXPECT_EQ(count_nodes<ov::op::v17::SparseAttentionIndexer>(model), 0u);
    EXPECT_GE(count_nodes<ov::op::v11::TopK>(model), 1u);

    const auto indices = find_result(model, "qsa/block_indices");
    ASSERT_NE(indices, nullptr);
    EXPECT_EQ(indices->get_input_element_type(0), ov::element::i32);
    EXPECT_EQ(indices->get_input_partial_shape(0),
              (ov::PartialShape{1,
                                static_cast<ov::Dimension>(1),
                                static_cast<ov::Dimension>(sc.seq_len),
                                static_cast<ov::Dimension>(sc.token_budget / kBlock)}));
    const auto count = find_result(model, "qsa/block_count");
    ASSERT_NE(count, nullptr);
    EXPECT_EQ(count->get_input_element_type(0), ov::element::i32);
    EXPECT_EQ(count->get_input_partial_shape(0),
              (ov::PartialShape{1, static_cast<ov::Dimension>(1), static_cast<ov::Dimension>(sc.seq_len)}));
}

TEST(NPUWConvertSparseAttentionToDense, ReplacesSparseAttentionWithDenseSDPA) {
    auto model = build_model(Scenario{});
    EXPECT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));
    EXPECT_FALSE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));
    EXPECT_EQ(count_nodes<ov::op::v17::QSAPrepare>(model), 0u);
    EXPECT_EQ(count_nodes<ov::op::v17::SparseAttentionIndexer>(model), 0u);
    EXPECT_EQ(count_nodes<ov::op::v17::SparseAttention>(model), 0u);

    ASSERT_EQ(count_nodes<ov::op::v13::ScaledDotProductAttention>(model), 1u);
    for (const auto& node : model->get_ordered_ops()) {
        if (auto sdpa = ov::as_type_ptr<ov::op::v13::ScaledDotProductAttention>(node)) {
            EXPECT_EQ(sdpa->get_friendly_name(), "qsa/attention/npuw_dense_sdpa");
            EXPECT_EQ(sdpa->get_input_size(), 5u);  // query, key, value, mask, scale
        }
    }
}

namespace {

// Dense SDPA of an explicit selection (the block_indices/block_count come as inputs) against the sparse semantics: a
// query at the position p attends the keys at the positions <= p of the selected blocks and of its own block.
constexpr size_t kTopK = 2;

enum class Selection { Recent, Oldest, Empty };
enum class Tail { None, HeadMerge, HeadMergeSpecialZero, Identity };

// the blocks of a query at the logical position p, p = -1 for a padding query
std::vector<int64_t> select_blocks(Selection rule, int64_t p) {
    const int64_t visible = p >= 0 ? (p + 1) / static_cast<int64_t>(kBlock) : 0;
    const int64_t count = rule == Selection::Empty ? 0 : std::min<int64_t>(visible, kTopK);
    std::vector<int64_t> blocks;
    for (int64_t i = 0; i < count; ++i) {
        blocks.push_back(rule == Selection::Recent ? visible - 1 - i : i);
    }
    return blocks;
}

struct DenseInputs {
    std::vector<float> query, key, value;  // [1, H, L, E], [1, 1, S, E], [1, 1, S, Ev]
    size_t value_dim = kValDim;
};

DenseInputs make_dense_inputs(size_t value_dim = kValDim) {
    DenseInputs in;
    in.value_dim = value_dim;
    for (size_t i = 0; i < kQueryHeads * kSeq * kAttnDim; ++i) {
        in.query.push_back(std::sin(0.37f * static_cast<float>(i) + 0.5f));
    }
    for (size_t i = 0; i < kSeq * kAttnDim; ++i) {
        in.key.push_back(std::cos(0.23f * static_cast<float>(i)));
    }
    for (size_t i = 0; i < kSeq * value_dim; ++i) {
        in.value.push_back(std::sin(0.11f * static_cast<float>(i) + 1.0f));
    }
    return in;
}

// the selected blocks of the query head `head` at the slot `row` with the logical position p
using BlocksOf = std::function<std::vector<int64_t>(size_t head, size_t row, int64_t p)>;

// [H][L][Ev]: the left padding of `pad` slots has the logical position -1, the queries are the last L = S slots
std::vector<float> dense_reference(size_t pad, const BlocksOf& blocks_of, const DenseInputs& in) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(kAttnDim));
    const auto position = [&](size_t slot) {
        return slot >= pad ? static_cast<int64_t>(slot - pad) : int64_t{-1};
    };
    std::vector<float> out(kQueryHeads * kSeq * in.value_dim, 0.0f);
    for (size_t h = 0; h < kQueryHeads; ++h) {
        for (size_t i = 0; i < kSeq; ++i) {
            const int64_t p = position(i);
            const auto blocks = blocks_of(h, i, p);
            std::vector<size_t> keys;
            std::vector<float> logits;
            for (size_t s = 0; s < kSeq; ++s) {
                const int64_t ps = position(s);
                if (ps < 0 || ps > p) {
                    continue;
                }
                const int64_t block = ps / static_cast<int64_t>(kBlock);
                const bool selected = std::find(blocks.begin(), blocks.end(), block) != blocks.end();
                if (!selected && block != (p + 1) / static_cast<int64_t>(kBlock)) {
                    continue;
                }
                float dot = 0.0f;
                for (size_t d = 0; d < kAttnDim; ++d) {
                    dot += in.query[(h * kSeq + i) * kAttnDim + d] * in.key[s * kAttnDim + d];
                }
                keys.push_back(s);
                logits.push_back(scale * dot);
            }
            if (keys.empty()) {
                continue;  // a query without attended keys produces zeros
            }
            const float max_logit = *std::max_element(logits.begin(), logits.end());
            float sum = 0.0f;
            for (auto& logit : logits) {
                logit = std::exp(logit - max_logit);
                sum += logit;
            }
            for (size_t k = 0; k < keys.size(); ++k) {
                for (size_t e = 0; e < in.value_dim; ++e) {
                    out[(h * kSeq + i) * in.value_dim + e] += logits[k] / sum * in.value[keys[k] * in.value_dim + e];
                }
            }
        }
    }
    return out;
}

std::vector<float> dense_reference(size_t pad, const std::vector<Selection>& rules, const DenseInputs& in) {
    return dense_reference(
        pad,
        [&](size_t head, size_t, int64_t p) {
            return select_blocks(rules.size() == 1 ? rules[0] : rules[head], p);
        },
        in);
}

using AddParam =
    std::function<std::shared_ptr<ov::op::v0::Parameter>(ov::element::Type, const ov::Shape&, const std::string&)>;

// QSAPrepare gives the pass the block size and the states, its keys are not used by the models below
std::shared_ptr<ov::op::v17::QSAPrepare> add_qsa_prepare(const AddParam& param) {
    auto raw = param(ov::element::f32, {1, kSeq, kHeadDim}, "qsa/raw");
    auto past_blocks = param(ov::element::f32, {1, kPastCapacity, kHeadDim}, past_state_name("block_index_key"));
    auto past_inc_raw = param(ov::element::f32, {1, kBlock - 1, kHeadDim}, past_state_name("incomplete_index_key"));
    auto k_norm = param(ov::element::f32, {kHeadDim}, "qsa/k_norm");
    const auto empty = std::make_shared<ov::op::v0::Constant>(ov::element::f32, ov::Shape{0});
    auto key_length =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{kSeq});
    return std::make_shared<ov::op::v17::QSAPrepare>(raw->output(0),
                                                     past_blocks->output(0),
                                                     key_length->output(0),
                                                     empty->output(0),
                                                     empty->output(0),
                                                     k_norm->output(0),
                                                     past_inc_raw->output(0),
                                                     empty->output(0),
                                                     static_cast<int64_t>(kBlock),
                                                     1e-6f);
}

ov::ResultVector qsa_state_results(const std::shared_ptr<ov::op::v17::QSAPrepare>& prepare) {
    const auto state = [&](const ov::Output<ov::Node>& output, const std::string& name) {
        auto result = std::make_shared<ov::op::v0::Result>(output);
        result->get_output_tensor(0).set_names({name});
        return result;
    };
    return {state(prepare->output(0), present_state_name("block_index_key")),
            state(prepare->output(1), present_state_name("incomplete_index_key"))};
}
std::shared_ptr<ov::Model> build_explicit_model(size_t selection_heads,
                                                Tail tail,
                                                size_t value_dim = kValDim,
                                                bool kv_concat = false) {
    ov::ParameterVector params;
    const auto param = [&](ov::element::Type type, const ov::Shape& shape, const std::string& name) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, shape);
        p->set_friendly_name(name);
        p->get_output_tensor(0).set_names({name});
        params.push_back(p);
        return p;
    };
    param(ov::element::f32, {1, kSeq}, "attention_mask");
    const auto prepare = add_qsa_prepare(param);
    auto query = param(ov::element::f32, {1, kQueryHeads, kSeq, kAttnDim}, "query");
    ov::Output<ov::Node> key, value;
    if (kv_concat) {
        // the past KV cache input and the new tokens, concatenated like in the model
        const size_t past = kSeq / 2;
        const auto concat = [&](const std::string& kind, size_t dim) {
            auto past_input = param(ov::element::f32, {1, kKVHeads, past, dim}, "past_key_values.0." + kind);
            auto new_input = param(ov::element::f32, {1, kKVHeads, kSeq - past, dim}, "new_" + kind);
            return std::make_shared<ov::op::v0::Concat>(ov::OutputVector{past_input, new_input}, 2)->output(0);
        };
        key = concat("key", kAttnDim);
        value = concat("value", value_dim);
    } else {
        key = param(ov::element::f32, {1, kKVHeads, kSeq, kAttnDim}, "key")->output(0);
        value = param(ov::element::f32, {1, kKVHeads, kSeq, value_dim}, "value")->output(0);
    }
    auto indices = param(ov::element::i32, {1, selection_heads, kSeq, kTopK}, "block_indices");
    auto count = param(ov::element::i32, {1, selection_heads, kSeq}, "block_count");

    auto attention = std::make_shared<ov::op::v17::SparseAttention>(query->output(0),
                                                                    key,
                                                                    value,
                                                                    indices->output(0),
                                                                    count->output(0),
                                                                    static_cast<int64_t>(kBlock),
                                                                    1,
                                                                    true);
    attention->set_friendly_name("qsa/attention");
    ov::Output<ov::Node> out = attention->output(0);
    if (tail != Tail::None) {
        // HeadMerge: [N, H, L, Ev] -> [N, L, H, Ev] -> [N, L, H * Ev] (the special zero copies N and L, as in the
        // model); Identity keeps the order, the shape is the same
        const std::vector<int64_t> order =
            tail == Tail::Identity ? std::vector<int64_t>{0, 1, 2, 3} : std::vector<int64_t>{0, 2, 1, 3};
        const bool special_zero = tail == Tail::HeadMergeSpecialZero;
        const int64_t merged_width = static_cast<int64_t>(kQueryHeads * value_dim);
        const std::vector<int64_t> target = special_zero
                                                ? std::vector<int64_t>{0, 0, merged_width}
                                                : std::vector<int64_t>{1, static_cast<int64_t>(kSeq), merged_width};
        auto transpose = std::make_shared<ov::op::v1::Transpose>(
            out,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, order));
        auto reshape =
            std::make_shared<ov::op::v1::Reshape>(transpose,
                                                  ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, target),
                                                  special_zero);
        out = reshape->output(0);
    }
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(out)};
    for (const auto& result : qsa_state_results(prepare)) {
        results.push_back(result);
    }
    return std::make_shared<ov::Model>(results, params);
}

bool cpu_plugin_available() {
    ov::Core core;
    const auto devices = core.get_available_devices();
    return std::find(devices.begin(), devices.end(), "CPU") != devices.end();
}
// converts the model and runs the dense SDPA on the CPU plugin
std::vector<float> run_dense(const std::shared_ptr<ov::Model>& model,
                             size_t pad,
                             const std::vector<Selection>& rules,
                             const DenseInputs& in) {
    EXPECT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));

    const size_t selection_heads = rules.size();
    std::vector<float> mask(kSeq, 1.0f);
    std::fill(mask.begin(), mask.begin() + pad, 0.0f);
    std::vector<int32_t> indices(selection_heads * kSeq * kTopK, 0), counts(selection_heads * kSeq, 0);
    for (size_t h = 0; h < selection_heads; ++h) {
        for (size_t i = 0; i < kSeq; ++i) {
            const int64_t p = i >= pad ? static_cast<int64_t>(i - pad) : int64_t{-1};
            const auto blocks = select_blocks(rules[h], p);
            counts[h * kSeq + i] = static_cast<int32_t>(blocks.size());
            for (size_t k = 0; k < blocks.size(); ++k) {
                indices[(h * kSeq + i) * kTopK + k] = static_cast<int32_t>(blocks[k]);
            }
        }
    }

    ov::TensorVector inputs;
    for (const auto& p : model->get_parameters()) {
        const auto& name = p->get_friendly_name();
        const auto copy = [&](const auto& data) {
            ov::Tensor t(p->get_element_type(), p->get_shape());
            OPENVINO_ASSERT(data.size() == t.get_size(),
                            "input ",
                            name,
                            ": ",
                            data.size(),
                            " values for ",
                            t.get_size());
            std::copy(data.begin(), data.end(), t.data<typename std::decay_t<decltype(data)>::value_type>());
            inputs.push_back(t);
        };
        if (name == "attention_mask") {
            copy(mask);
        } else if (name == "query") {
            copy(in.query);
        } else if (name == "key") {
            copy(in.key);
        } else if (name == "value") {
            copy(in.value);
        } else if (name == "block_indices") {
            copy(indices);
        } else if (name == "block_count") {
            copy(counts);
        } else {
            copy(std::vector<float>(p->get_output_tensor(0).get_shape().empty() ? 1 : ov::shape_size(p->get_shape())));
        }
    }
    // only the attention output is evaluated, not the state updates of the decomposed QSAPrepare
    auto attention_model =
        std::make_shared<ov::Model>(ov::OutputVector{model->get_results()[0]->input_value(0)}, model->get_parameters());
    ov::Core core;
    auto request = core.compile_model(attention_model, "CPU", ov::hint::inference_precision(ov::element::f32))
                       .create_infer_request();
    for (size_t i = 0; i < inputs.size(); ++i) {
        request.set_input_tensor(i, inputs[i]);
    }
    request.infer();
    const auto output = request.get_output_tensor(0);
    const auto* data = output.data<float>();
    return std::vector<float>(data, data + output.get_size());
}

void expect_close(const std::vector<float>& actual, const std::vector<float>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        ASSERT_NEAR(actual[i], expected[i], 1e-4f) << "element " << i;
    }
}

// the SDPA output reordered like the tail of the model: [H][L][Ev] -> [L][H * Ev] for the head merge
std::vector<float> merge_heads(const std::vector<float>& heads, size_t value_dim) {
    std::vector<float> merged(heads.size());
    for (size_t h = 0; h < kQueryHeads; ++h) {
        for (size_t i = 0; i < kSeq; ++i) {
            for (size_t e = 0; e < value_dim; ++e) {
                merged[i * kQueryHeads * value_dim + h * value_dim + e] = heads[(h * kSeq + i) * value_dim + e];
            }
        }
    }
    return merged;
}

}  // namespace

// The causal tail of a query is its own block up to its position. The queries just before and at a block boundary (p =
// 2, 3, 4, 7, 8), a left-padded chunk (the padding queries have no keys) and one or two selection heads are covered.
TEST(NPUWConvertSparseAttentionToDense, DenseMaskFollowsTheSparseSemantics) {
    if (!cpu_plugin_available()) {
        GTEST_SKIP() << "the CPU plugin is needed to run the converted graph";
    }
    const auto in = make_dense_inputs();
    const std::vector<std::vector<Selection>> selections{{Selection::Recent},
                                                         {Selection::Oldest},
                                                         {Selection::Recent, Selection::Oldest}};
    for (const size_t pad : {size_t{0}, size_t{3}}) {
        for (const auto& rules : selections) {
            SCOPED_TRACE("pad " + std::to_string(pad) + ", selection heads " + std::to_string(rules.size()));
            auto model = build_explicit_model(rules.size(), Tail::None);
            expect_close(run_dense(model, pad, rules, in), dense_reference(pad, rules, in));
        }
    }
}

// An explicit selection can be empty: the queries without a tail (p + 1 is a multiple of the block size) have no keys
// and must produce zeros, not the result of a fully masked SDPA.
TEST(NPUWConvertSparseAttentionToDense, EmptyExplicitSelectionGivesZeroRows) {
    if (!cpu_plugin_available()) {
        GTEST_SKIP() << "the CPU plugin is needed to run the converted graph";
    }
    const auto in = make_dense_inputs();
    const std::vector<Selection> rules{Selection::Empty};
    for (const size_t pad : {size_t{0}, size_t{3}}) {
        SCOPED_TRACE("pad " + std::to_string(pad));
        auto model = build_explicit_model(1, Tail::None);
        const auto out = run_dense(model, pad, rules, in);
        const auto expected = dense_reference(pad, rules, in);
        expect_close(out, expected);
        // the query at p = 3 (slot pad + 3) ends its block, so its row is zero while p = 2 attends its tail
        float row3 = 0.0f, row2 = 0.0f;
        for (size_t e = 0; e < kValDim; ++e) {
            row3 += std::abs(out[(pad + 3) * kValDim + e]);
            row2 += std::abs(out[(pad + 2) * kValDim + e]);
        }
        EXPECT_EQ(row3, 0.0f);
        EXPECT_GT(row2, 0.0f);
    }
}

namespace {

// The isolated form of the dense attention: SDPA -> Transpose -> Reshape -> Select. It is built from the ordinary form
// (SDPA -> Select -> Transpose -> Reshape) by moving the zeroing after the head merge.
void move_zeroing_after_head_merge(const std::shared_ptr<ov::Model>& model) {
    const auto single_user = [](const ov::Output<ov::Node>& output) {
        const auto users = output.get_target_inputs();
        OPENVINO_ASSERT(users.size() == 1);
        return users.begin()->get_node()->shared_from_this();
    };
    std::shared_ptr<ov::op::v1::Select> zeroing;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_friendly_name() == "qsa/attention") {
            zeroing = ov::as_type_ptr<ov::op::v1::Select>(node);
        }
    }
    OPENVINO_ASSERT(zeroing);
    const auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(single_user(zeroing->output(0)));
    OPENVINO_ASSERT(transpose);
    const auto reshape = ov::as_type_ptr<ov::op::v1::Reshape>(single_user(transpose->output(0)));
    OPENVINO_ASSERT(reshape);

    const auto has_keys = zeroing->input_value(0);  // [N, 1, L, 1]
    const auto zero = zeroing->input_value(2);
    transpose->input(0).replace_source_output(zeroing->input_value(1));
    const auto merged_consumers = reshape->output(0).get_target_inputs();
    const auto row_has_keys = std::make_shared<ov::op::v0::Squeeze>(
        std::make_shared<ov::op::v1::Transpose>(has_keys,
                                                ov::op::v0::Constant::create(ov::element::i64, {4}, {0, 2, 1, 3})),
        ov::op::v0::Constant::create(ov::element::i64, {1}, {3}));
    const auto moved = std::make_shared<ov::op::v1::Select>(row_has_keys, reshape->output(0), zero);
    for (const auto& consumer : merged_consumers) {
        consumer.replace_source_output(moved->output(0));
    }
    // the zeroing takes the name and the tensor names of the head merge that fed the consumers
    moved->set_friendly_name(reshape->get_friendly_name());
    reshape->set_friendly_name(reshape->get_friendly_name() + "/npuw_head_merge");
    moved->output(0).set_names(reshape->output(0).get_names());
    reshape->output(0).set_names({});
}

// The zeroing of the padding queries follows the head merge (SDPA -> Transpose {0, 2, 1, 3} -> Reshape -> Select), so
// that the SDPA output goes straight to the merge. Any other Transpose/Reshape pair, a value head size other than the
// query one, or isolate_sdpa off keeps it on the SDPA output, as before.
class NPUWConvertSparseAttentionToDenseZeroing : public TransformationTestsF {
protected:
    void run(Tail tail, size_t value_dim, bool isolate_sdpa, bool moved) {
        model = build_explicit_model(1, tail, value_dim);
        manager.register_pass<ov::npuw::ConvertSparseAttentionToDense>(static_cast<uint32_t>(kSeq), isolate_sdpa);

        model_ref = build_explicit_model(1, tail, value_dim);
        ASSERT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq, false).run_on_model(model_ref));
        if (moved) {
            move_zeroing_after_head_merge(model_ref);
        }
    }
};

}  // namespace

TEST_F(NPUWConvertSparseAttentionToDenseZeroing, MovesAfterTheHeadMerge) {
    run(Tail::HeadMerge, kAttnDim, true, true);
}

TEST_F(NPUWConvertSparseAttentionToDenseZeroing, MovesAfterTheHeadMergeWithSpecialZero) {
    run(Tail::HeadMergeSpecialZero, kAttnDim, true, true);
}

TEST_F(NPUWConvertSparseAttentionToDenseZeroing, StaysOnTheSdpaWithoutIsolation) {
    run(Tail::HeadMerge, kAttnDim, false, false);
}

TEST_F(NPUWConvertSparseAttentionToDenseZeroing, StaysOnTheSdpaForAnotherTranspose) {
    run(Tail::Identity, kAttnDim, true, false);
}

TEST_F(NPUWConvertSparseAttentionToDenseZeroing, StaysOnTheSdpaForAnotherValueHeadSize) {
    run(Tail::HeadMerge, kValDim, true, false);
}

// The rows of the padding queries stay zero after the head merge, the others keep the attention values.
TEST(NPUWConvertSparseAttentionToDense, ZeroedRowsSurviveTheHeadMerge) {
    if (!cpu_plugin_available()) {
        GTEST_SKIP() << "the CPU plugin is needed to run the converted graph";
    }
    const std::vector<Selection> rules{Selection::Recent};
    for (const size_t value_dim : {kAttnDim, kValDim}) {
        const auto in = make_dense_inputs(value_dim);
        for (const auto tail : {Tail::HeadMerge, Tail::HeadMergeSpecialZero, Tail::Identity}) {
            SCOPED_TRACE(std::string(tail == Tail::Identity ? "identity transpose" : "head merge") + ", value size " +
                         std::to_string(value_dim));
            auto model = build_explicit_model(1, tail, value_dim);
            const auto out = run_dense(model, 3, rules, in);
            const auto heads = dense_reference(3, rules, in);
            expect_close(out, tail == Tail::Identity ? heads : merge_heads(heads, value_dim));
        }
    }
}

// The attention isolation of HFA and PYRAMID matches past KV Concat -> SDPA -> Transpose -> Reshape, so it finds the
// dense SDPA only when the zeroing follows the head merge.
TEST(NPUWConvertSparseAttentionToDense, DenseSdpaIsIsolatedAsAnAttentionBlock) {
    for (const bool isolate_sdpa : {true, false}) {
        SCOPED_TRACE("isolate_sdpa " + std::to_string(isolate_sdpa));
        auto model = build_explicit_model(1, Tail::HeadMerge, kAttnDim, true);
        ASSERT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq, isolate_sdpa).run_on_model(model));

        auto opt_desc = std::make_shared<::intel_npu::OptionsDesc>();
        ::intel_npu::registerNPUWOptions(*opt_desc);
        ::intel_npu::Config cfg(opt_desc);
        cfg.update({{"NPUW_ONLINE_PIPELINE", "REP"}, {"NPUW_ONLINE_ISOLATE", "P:SDPA/attn"}});
        const auto ens = ov::npuw::online::buildPartitioning(model, cfg);

        const auto attn_groups = std::count_if(ens.groups.begin(), ens.groups.end(), [](const ov::npuw::Group& group) {
            return group.gettag() == "attn";
        });
        EXPECT_EQ(attn_groups, isolate_sdpa ? 1 : 0);
    }
}

namespace {

// The index heads of the indexer are summed by slices; the weights make the heads count differently.
constexpr size_t kWeightedHeads = 3;

struct IndexerData {
    std::vector<float> query, keys, weights;  // [1, Hi, L, Di], [1, B, Di], [1, L, Hi]
};

IndexerData make_indexer_data() {
    IndexerData d;
    for (size_t i = 0; i < kWeightedHeads * kSeq * kHeadDim; ++i) {
        d.query.push_back(std::sin(0.31f * static_cast<float>(i) + 0.2f));
    }
    for (size_t i = 0; i < kBlocks * kHeadDim; ++i) {
        d.keys.push_back(std::cos(0.17f * static_cast<float>(i) + 0.4f));
    }
    // the blocks 1 and 3 tie for every query
    std::copy(d.keys.begin() + kHeadDim, d.keys.begin() + 2 * kHeadDim, d.keys.begin() + 3 * kHeadDim);
    for (size_t row = 0; row < kSeq; ++row) {
        for (size_t h = 0; h < kWeightedHeads; ++h) {
            d.weights.push_back(0.4f + 0.7f * static_cast<float>(h * h) +
                                0.2f * std::sin(0.9f * static_cast<float>(row)));
        }
    }
    return d;
}

// The selection of the original reduction: the sum over the index heads of relu(q . k) * w for the visible blocks,
// the stable top-k (equal scores: the smaller block first), -1 for the unused slots. Rows: [L][topk] and counts [L].
void indexer_reference(size_t pad,
                       bool weighted,
                       const IndexerData& d,
                       std::vector<int32_t>& indices,
                       std::vector<int32_t>& counts) {
    indices.assign(kSeq * kTopK, -1);
    counts.assign(kSeq, 0);
    for (size_t i = 0; i < kSeq; ++i) {
        const int64_t p = i >= pad ? static_cast<int64_t>(i - pad) : int64_t{-1};
        const int64_t visible = p >= 0 ? (p + 1) / static_cast<int64_t>(kBlock) : 0;
        std::vector<std::pair<float, int32_t>> scored;
        for (int64_t b = 0; b < visible; ++b) {
            float sum = 0.0f;
            for (size_t h = 0; h < kWeightedHeads; ++h) {
                float dot = 0.0f;
                for (size_t k = 0; k < kHeadDim; ++k) {
                    dot += d.query[(h * kSeq + i) * kHeadDim + k] * d.keys[static_cast<size_t>(b) * kHeadDim + k];
                }
                sum += std::max(dot, 0.0f) * (weighted ? d.weights[i * kWeightedHeads + h] : 1.0f);
            }
            scored.emplace_back(sum, static_cast<int32_t>(b));
        }
        std::stable_sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        counts[i] = static_cast<int32_t>(std::min<size_t>(scored.size(), kTopK));
        for (int32_t k = 0; k < counts[i]; ++k) {
            indices[i * kTopK + k] = scored[k].second;
        }
    }
}

// the indexer alone: it selects kTopK of the kBlocks blocks, so that the scoring and the top-k stay in the graph
std::shared_ptr<ov::Model> build_indexer_model(bool weighted) {
    ov::ParameterVector params;
    const auto param = [&](ov::element::Type type, const ov::Shape& shape, const std::string& name) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, shape);
        p->set_friendly_name(name);
        p->get_output_tensor(0).set_names({name});
        params.push_back(p);
        return p;
    };
    param(ov::element::f32, {1, kSeq}, "attention_mask");
    const auto prepare = add_qsa_prepare(param);
    auto query = param(ov::element::f32, {1, kWeightedHeads, kSeq, kHeadDim}, "index_query");
    auto keys = param(ov::element::f32, {1, kBlocks, kHeadDim}, "index_keys");
    auto weights = weighted ? param(ov::element::f32, {1, kSeq, kWeightedHeads}, "index_weights") : nullptr;
    auto key_length =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{kSeq});
    const int64_t budget = kTopK * kBlock;
    std::shared_ptr<ov::op::v17::SparseAttentionIndexer> indexer;
    if (weighted) {
        indexer = std::make_shared<ov::op::v17::SparseAttentionIndexer>(query->output(0),
                                                                        keys->output(0),
                                                                        key_length->output(0),
                                                                        weights->output(0),
                                                                        static_cast<int64_t>(kBlock),
                                                                        budget,
                                                                        1);
    } else {
        indexer = std::make_shared<ov::op::v17::SparseAttentionIndexer>(query->output(0),
                                                                        keys->output(0),
                                                                        key_length->output(0),
                                                                        static_cast<int64_t>(kBlock),
                                                                        budget,
                                                                        1);
    }
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(indexer->output(0)),
                             std::make_shared<ov::op::v0::Result>(indexer->output(1))};
    for (const auto& result : qsa_state_results(prepare)) {
        results.push_back(result);
    }
    return std::make_shared<ov::Model>(results, params);
}

}  // namespace

// The index heads are summed by strided slices instead of a ReduceSum: the selected blocks and their counts must stay
// those of the reduction, with and without the head weights, for left-padded and not padded chunks, and with tied
// scores.
TEST(NPUWConvertSparseAttentionToDense, IndexerSelectsTheBlocksOfTheHeadSum) {
    if (!cpu_plugin_available()) {
        GTEST_SKIP() << "the CPU plugin is needed to run the converted graph";
    }
    const auto data = make_indexer_data();
    std::vector<int32_t> weighted_indices, unweighted_indices, counts;
    indexer_reference(0, true, data, weighted_indices, counts);
    indexer_reference(0, false, data, unweighted_indices, counts);
    EXPECT_NE(weighted_indices, unweighted_indices) << "the weights have to change the selection in this data";

    for (const bool weighted : {false, true}) {
        for (const size_t pad : {size_t{0}, size_t{3}}) {
            SCOPED_TRACE(std::string(weighted ? "weighted" : "unit weights") + ", pad " + std::to_string(pad));
            auto model = build_indexer_model(weighted);
            ASSERT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));

            std::vector<float> mask(kSeq, 1.0f);
            std::fill(mask.begin(), mask.begin() + pad, 0.0f);
            ov::TensorVector inputs;
            for (const auto& p : model->get_parameters()) {
                const auto& name = p->get_friendly_name();
                ov::Tensor t(p->get_element_type(), p->get_shape());
                std::fill_n(static_cast<char*>(t.data()), t.get_byte_size(), char{0});
                const auto fill = [&](const std::vector<float>& values) {
                    std::copy(values.begin(), values.end(), t.data<float>());
                };
                if (name == "attention_mask") {
                    fill(mask);
                } else if (name == "index_query") {
                    fill(data.query);
                } else if (name == "index_keys") {
                    fill(data.keys);
                } else if (name == "index_weights") {
                    fill(data.weights);
                }
                inputs.push_back(t);
            }
            auto selection = std::make_shared<ov::Model>(
                ov::OutputVector{model->get_results()[0]->input_value(0), model->get_results()[1]->input_value(0)},
                model->get_parameters());
            ov::Core core;
            auto request = core.compile_model(selection, "CPU", ov::hint::inference_precision(ov::element::f32))
                               .create_infer_request();
            for (size_t i = 0; i < inputs.size(); ++i) {
                request.set_input_tensor(i, inputs[i]);
            }
            request.infer();

            std::vector<int32_t> expected_indices, expected_counts;
            indexer_reference(pad, weighted, data, expected_indices, expected_counts);
            const auto indices = request.get_output_tensor(0);
            const auto counts_out = request.get_output_tensor(1);
            ASSERT_EQ(indices.get_size(), expected_indices.size());
            ASSERT_EQ(counts_out.get_size(), expected_counts.size());
            EXPECT_EQ(std::vector<int32_t>(indices.data<int32_t>(), indices.data<int32_t>() + indices.get_size()),
                      expected_indices);
            EXPECT_EQ(
                std::vector<int32_t>(counts_out.data<int32_t>(), counts_out.data<int32_t>() + counts_out.get_size()),
                expected_counts);
        }
    }
}

namespace {

// The indexer feeds the attention: the attention reuses the selected blocks, and the zeroing of the padding queries
// follows from the query positions
std::shared_ptr<ov::Model> build_composed_model() {
    ov::ParameterVector params;
    const auto param = [&](ov::element::Type type, const ov::Shape& shape, const std::string& name) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, shape);
        p->set_friendly_name(name);
        p->get_output_tensor(0).set_names({name});
        params.push_back(p);
        return p;
    };
    param(ov::element::f32, {1, kSeq}, "attention_mask");
    const auto prepare = add_qsa_prepare(param);
    auto index_query = param(ov::element::f32, {1, kWeightedHeads, kSeq, kHeadDim}, "index_query");
    auto index_keys = param(ov::element::f32, {1, kBlocks, kHeadDim}, "index_keys");
    auto index_weights = param(ov::element::f32, {1, kSeq, kWeightedHeads}, "index_weights");
    auto query = param(ov::element::f32, {1, kQueryHeads, kSeq, kAttnDim}, "query");
    auto key = param(ov::element::f32, {1, kKVHeads, kSeq, kAttnDim}, "key");
    auto value = param(ov::element::f32, {1, kKVHeads, kSeq, kValDim}, "value");
    auto key_length =
        std::make_shared<ov::op::v0::Constant>(ov::element::i64, ov::Shape{1}, std::vector<int64_t>{kSeq});
    // kTopK of the kBlocks blocks
    auto indexer = std::make_shared<ov::op::v17::SparseAttentionIndexer>(index_query->output(0),
                                                                         index_keys->output(0),
                                                                         key_length->output(0),
                                                                         index_weights->output(0),
                                                                         static_cast<int64_t>(kBlock),
                                                                         kTopK * kBlock,
                                                                         1);
    auto attention = std::make_shared<ov::op::v17::SparseAttention>(query->output(0),
                                                                    key->output(0),
                                                                    value->output(0),
                                                                    indexer->output(0),
                                                                    indexer->output(1),
                                                                    static_cast<int64_t>(kBlock),
                                                                    1,
                                                                    true);
    ov::ResultVector results{std::make_shared<ov::op::v0::Result>(attention->output(0))};
    for (const auto& result : qsa_state_results(prepare)) {
        results.push_back(result);
    }
    return std::make_shared<ov::Model>(results, params);
}

}  // namespace

// The normal path: the indexer selects the blocks and the attention reuses them, so that the padding queries are zeroed
// by the query positions (a valid causal query always has keys). The attention output must follow the sparse semantics
// for the selection of the indexer: padded and valid queries, the queries just before and at a block boundary.
TEST(NPUWConvertSparseAttentionToDense, ComposedIndexerAndAttentionFollowTheSparseSemantics) {
    if (!cpu_plugin_available()) {
        GTEST_SKIP() << "the CPU plugin is needed to run the converted graph";
    }
    const auto indexer_data = make_indexer_data();
    const auto in = make_dense_inputs();
    for (const size_t pad : {size_t{0}, size_t{3}}) {
        SCOPED_TRACE("pad " + std::to_string(pad));
        auto model = build_composed_model();
        ASSERT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model));

        std::vector<float> mask(kSeq, 1.0f);
        std::fill(mask.begin(), mask.begin() + pad, 0.0f);
        ov::TensorVector inputs;
        for (const auto& p : model->get_parameters()) {
            const auto& name = p->get_friendly_name();
            ov::Tensor t(p->get_element_type(), p->get_shape());
            std::fill_n(static_cast<char*>(t.data()), t.get_byte_size(), char{0});
            const auto fill = [&](const std::vector<float>& values) {
                ASSERT_EQ(values.size(), t.get_size());
                std::copy(values.begin(), values.end(), t.data<float>());
            };
            if (name == "attention_mask") {
                fill(mask);
            } else if (name == "index_query") {
                fill(indexer_data.query);
            } else if (name == "index_keys") {
                fill(indexer_data.keys);
            } else if (name == "index_weights") {
                fill(indexer_data.weights);
            } else if (name == "query") {
                fill(in.query);
            } else if (name == "key") {
                fill(in.key);
            } else if (name == "value") {
                fill(in.value);
            }
            inputs.push_back(t);
        }
        auto attention_model = std::make_shared<ov::Model>(ov::OutputVector{model->get_results()[0]->input_value(0)},
                                                           model->get_parameters());
        ov::Core core;
        auto request = core.compile_model(attention_model, "CPU", ov::hint::inference_precision(ov::element::f32))
                           .create_infer_request();
        for (size_t i = 0; i < inputs.size(); ++i) {
            request.set_input_tensor(i, inputs[i]);
        }
        request.infer();
        const auto output = request.get_output_tensor(0);
        const std::vector<float> actual(output.data<float>(), output.data<float>() + output.get_size());

        std::vector<int32_t> indices, counts;
        indexer_reference(pad, true, indexer_data, indices, counts);
        const auto expected = dense_reference(
            pad,
            [&](size_t, size_t row, int64_t) {
                std::vector<int64_t> blocks;
                for (int32_t k = 0; k < counts[row]; ++k) {
                    blocks.push_back(indices[row * kTopK + k]);
                }
                return blocks;
            },
            in);
        expect_close(actual, expected);

        // the query at p = 3 (slot pad + 3) ends its block and attends the selected block 0, p = 0 only its own tail
        float row3 = 0.0f, row0 = 0.0f;
        for (size_t e = 0; e < kValDim; ++e) {
            row3 += std::abs(actual[(pad + 3) * kValDim + e]);
            row0 += std::abs(actual[pad * kValDim + e]);
        }
        EXPECT_GT(row3, 0.0f);
        EXPECT_GT(row0, 0.0f);
        for (size_t slot = 0; slot < pad; ++slot) {
            for (size_t e = 0; e < kValDim; ++e) {
                EXPECT_EQ(actual[slot * kValDim + e], 0.0f);
            }
        }
    }
}

// The pyramid attention rewrites a folded context length in a Broadcast target to 1, which is valid for the
// BIDIRECTIONAL mode only (a NUMPY Broadcast of an input dimension S to 1 fails). The head repeats that feed the SDPA
// (the key, the value and, for several selection heads, the mask) carry the context length and must not use the NUMPY
// mode. The reference is the converted graph with those Broadcasts set to BIDIRECTIONAL explicitly.
class NPUWConvertSparseAttentionToDenseBroadcast : public TransformationTestsF,
                                                   public ::testing::WithParamInterface<size_t> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        manager.register_pass<ov::npuw::ConvertSparseAttentionToDense>(static_cast<uint32_t>(kSeq));
    }
};

TEST_P(NPUWConvertSparseAttentionToDenseBroadcast, ContextLengthBroadcastsAreBidirectional) {
    const size_t selection_heads = GetParam();
    model = build_explicit_model(selection_heads, Tail::None);

    model_ref = build_explicit_model(selection_heads, Tail::None);
    ASSERT_TRUE(ov::npuw::ConvertSparseAttentionToDense(kSeq).run_on_model(model_ref));
    std::shared_ptr<ov::Node> sdpa;
    for (const auto& node : model_ref->get_ordered_ops()) {
        if (node->get_friendly_name() == "qsa/attention/npuw_dense_sdpa") {
            sdpa = node;
        }
    }
    ASSERT_NE(sdpa, nullptr);
    for (const size_t input : {size_t{1}, size_t{2}, size_t{3}}) {
        // a single selection head broadcasts the mask inside the SDPA
        if (input == 3 && selection_heads == 1) {
            continue;
        }
        const auto reshape = sdpa->input_value(input).get_node_shared_ptr();
        ASSERT_TRUE(ov::is_type<ov::op::v1::Reshape>(reshape)) << "SDPA input " << input;
        const auto broadcast = ov::as_type_ptr<ov::op::v3::Broadcast>(reshape->input_value(0).get_node_shared_ptr());
        ASSERT_NE(broadcast, nullptr) << "SDPA input " << input;
        broadcast->set_broadcast_spec(ov::op::BroadcastModeSpec(ov::op::BroadcastType::BIDIRECTIONAL));
    }
}

INSTANTIATE_TEST_SUITE_P(SelectionHeads,
                         NPUWConvertSparseAttentionToDenseBroadcast,
                         ::testing::Values(size_t{1}, size_t{2}),
                         [](const ::testing::TestParamInfo<size_t>& info) {
                             return std::to_string(info.param) + "SelectionHeads";
                         });