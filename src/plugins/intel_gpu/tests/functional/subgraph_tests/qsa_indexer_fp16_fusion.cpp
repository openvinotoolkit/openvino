// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_constants.hpp"
#include "openvino/op/paged_qsa_indexer.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/qsa_prepare.hpp"
#include "openvino/op/sparse_attention_indexer.hpp"
#include "openvino/opsets/opset1.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/properties.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {

constexpr int64_t kHeads = 2;  // index-query heads; GPU supports one index-key head
constexpr int64_t kHeadDim = 32;
constexpr int64_t kRotaryDim = 8;
constexpr int64_t kKeyBlockSize = 4;
constexpr int64_t kTopK = 2;
constexpr size_t kBatch = 2;
constexpr size_t kTokens = 13;
constexpr float kEpsilon = 1e-6f;  // the RMSNorm and the indexer epsilons must be equal

ov::Output<ov::Node> i64_const(const std::vector<int64_t>& values) {
    return ov::opset1::Constant::create(ov::element::i64, {values.size()}, values);
}

// The query RMSNorm gamma of the exported query.
std::vector<float> query_gamma() {
    std::vector<float> gamma(kHeadDim);
    for (int64_t i = 0; i < kHeadDim; ++i) {
        gamma[i] = 0.5f + 0.25f * static_cast<float>(i % 5);
    }
    return gamma;
}

// The query preprocessing as exported: the RMSNorm x / sqrt(mean(x ^ 2) + eps) * gamma of the [B, L, H, D] query,
// transposed to [B, H, L, D], then the rotate-half RoPE of its first kRotaryDim channels concatenated with the others.
ov::Output<ov::Node> exported_query(const ov::Output<ov::Node>& query, const ov::Output<ov::Node>& cos, const ov::Output<ov::Node>& sin) {
    using namespace ov::opset1;
    const auto scalar = [](float value) {
        return Constant::create(ov::element::f32, ov::Shape{}, {value});
    };
    const auto mean = std::make_shared<ReduceMean>(std::make_shared<Power>(query, scalar(2.0f)), i64_const({-1}), true);
    const auto rms = std::make_shared<Sqrt>(std::make_shared<Add>(mean, scalar(kEpsilon)));
    const auto gamma = Constant::create(ov::element::f32, ov::Shape{1, 1, 1, static_cast<size_t>(kHeadDim)}, query_gamma());
    const auto normed = std::make_shared<Multiply>(std::make_shared<Divide>(query, rms), gamma);
    const auto head_first = std::make_shared<Transpose>(normed, i64_const({0, 2, 1, 3}));
    const auto split = std::make_shared<VariadicSplit>(head_first, i64_const({3}), i64_const({kRotaryDim, kHeadDim - kRotaryDim}));
    const auto halves = std::make_shared<VariadicSplit>(split->output(0), i64_const({3}), i64_const({kRotaryDim / 2, kRotaryDim / 2}));
    const auto negated = std::make_shared<Multiply>(halves->output(1), scalar(-1.0f));
    const auto rotated = std::make_shared<Concat>(ov::OutputVector{negated, halves->output(0)}, -1);
    const auto with_heads = [](const ov::Output<ov::Node>& rows) {
        return std::make_shared<Unsqueeze>(rows, i64_const({1}));
    };
    const auto rope =
        std::make_shared<Add>(std::make_shared<Multiply>(split->output(0), with_heads(cos)), std::make_shared<Multiply>(rotated, with_heads(sin)));
    return std::make_shared<Concat>(ov::OutputVector{rope, split->output(1)}, -1);
}

// An f32 QSA indexer with the exported (decomposed) query RMSNorm and RoPE in front of it, which the plugin has to fuse
// into the indexer. The inputs are query, raw keys, cos, sin, query / key norm weights and then the dense or paged
// state; the query norm weight is unused, the exported gamma is a constant.
std::shared_ptr<ov::Model> make_model(bool paged) {
    using namespace ov::opset1;
    const auto param = [](const ov::PartialShape& shape, ov::element::Type type = ov::element::f32) {
        return std::make_shared<Parameter>(type, shape);
    };
    const auto query = param({-1, -1, kHeads, kHeadDim});
    const auto raw_keys = paged ? param({-1, kHeadDim}) : param({-1, -1, kHeadDim});
    const auto cos = param({-1, -1, kRotaryDim});
    const auto sin = param({-1, -1, kRotaryDim});
    const auto q_weight = param({kHeadDim});
    const auto k_weight = param({kHeadDim});
    // The tables are kept in f32 under f16 inference, as Sin / Cos outputs a plugin keeps precise.
    ov::disable_conversion(cos, ov::element::f16);
    ov::disable_conversion(sin, ov::element::f16);
    // The head-major [B, H, L, D] query.
    const auto rope = exported_query(query, cos, sin);

    ov::ParameterVector params{query, raw_keys, cos, sin, q_weight, k_weight};
    ov::OutputVector outputs;
    if (paged) {
        using InputIdx = ov::op::internal::PagedQSAIndexer::InputIdx;
        const auto flatten = [](const ov::Output<ov::Node>& data, int64_t width) {
            return std::make_shared<Reshape>(data, i64_const({-1, width}), false);
        };
        const auto past_lens = param({-1}, ov::element::i32);
        const auto subsequence_begins = param({-1}, ov::element::i32);
        const auto block_indices = param({-1}, ov::element::i32);
        const auto block_indices_begins = param({-1}, ov::element::i32);
        // The plugin sets the page dimensions of the caches.
        const auto key_cache = param({-1, 1, -1, kHeadDim}, ov::element::f16);
        const auto rope_cache = param({-1, -1, 2 * kRotaryDim}, ov::element::f16);
        const auto block_keys_cache = param({-1, 1, -1, kHeadDim}, ov::element::f16);
        params.insert(params.end(), {past_lens, subsequence_begins, block_indices, block_indices_begins, key_cache, rope_cache, block_keys_cache});

        ov::OutputVector args(InputIdx::COUNT);
        const auto token_major = std::make_shared<Transpose>(rope, i64_const({0, 2, 1, 3}));
        args[InputIdx::INDEX_QUERY] = flatten(token_major, kHeads * kHeadDim);
        args[InputIdx::RAW_INDEX_KEYS] = raw_keys;
        args[InputIdx::ROPE_COS] = flatten(cos, kRotaryDim);
        args[InputIdx::ROPE_SIN] = flatten(sin, kRotaryDim);
        args[InputIdx::Q_NORM_WEIGHT] = q_weight;
        args[InputIdx::K_NORM_WEIGHT] = k_weight;
        args[InputIdx::PAST_LENS] = past_lens;
        args[InputIdx::SUBSEQUENCE_BEGINS] = subsequence_begins;
        args[InputIdx::BLOCK_INDICES] = block_indices;
        args[InputIdx::BLOCK_INDICES_BEGINS] = block_indices_begins;
        args[InputIdx::INDEX_KEY_CACHE] = key_cache;
        args[InputIdx::INDEX_BLOCK_ROPE_CACHE] = rope_cache;
        args[InputIdx::BLOCK_INDEX_KEYS_CACHE] = block_keys_cache;

        ov::op::internal::PagedQSAIndexer::Config config;
        config.key_block_size = kKeyBlockSize;
        config.block_topk = kTopK;
        config.indexer_rotary_dim = kRotaryDim;
        config.indexer_head_dim = kHeadDim;
        config.epsilon = kEpsilon;
        config.query_norm = false;
        config.query_rope = false;
        const auto indexer = std::make_shared<ov::op::internal::PagedQSAIndexer>(args, config);
        outputs = {indexer->output(0), indexer->output(1)};
    } else {
        const auto block_keys = param({-1, -1, kHeadDim});
        const auto key_length = param({-1}, ov::element::i32);
        const auto past_raw_keys = param({-1, kKeyBlockSize - 1, kHeadDim});
        const auto past_rope = param({-1, 2 * kRotaryDim});
        params.insert(params.end(), {block_keys, key_length, past_raw_keys, past_rope});

        const auto prepare =
            std::make_shared<ov::op::v17::QSAPrepare>(raw_keys, block_keys, key_length, cos, sin, k_weight, past_raw_keys, past_rope, kKeyBlockSize, kEpsilon);
        const auto indexer =
            std::make_shared<ov::op::v17::SparseAttentionIndexer>(rope, prepare->output(0), key_length, kKeyBlockSize, kTopK * kKeyBlockSize, 1);
        outputs = {indexer->output(0), indexer->output(1)};
    }
    return std::make_shared<ov::Model>(outputs, params);
}

std::vector<ov::Tensor> make_inputs(const ov::CompiledModel& compiled, bool paged) {
    const auto random = [](const ov::element::Type& type, const ov::Shape& shape, double start, int seed) {
        return ov::test::utils::create_and_fill_tensor(type, shape, ov::test::utils::InputGenerateData(start, 2, 1000, seed));
    };
    const auto i32 = [](const std::vector<int32_t>& values) {
        ov::Tensor tensor(ov::element::i32, {values.size()});
        std::copy(values.begin(), values.end(), tensor.data<int32_t>());
        return tensor;
    };
    const auto rope_table = [](bool sine) {
        ov::Tensor tensor(ov::element::f32, {kBatch, kTokens, kRotaryDim});
        for (size_t i = 0; i < tensor.get_size(); ++i) {
            const auto position = static_cast<float>(i / kRotaryDim % kTokens);
            const float angle = position * 0.3f + static_cast<float>(i % (kRotaryDim / 2)) * 0.1f;
            tensor.data<float>()[i] = sine ? std::sin(angle) : std::cos(angle);
        }
        return tensor;
    };
    // The paged indexer takes the tokens of all sequences flattened.
    const auto keys_shape = paged ? ov::Shape{kBatch * kTokens, kHeadDim} : ov::Shape{kBatch, kTokens, kHeadDim};

    // The query norm weight input is unused: the reference reads the exported gamma from it.
    ov::Tensor q_weight(ov::element::f32, {static_cast<size_t>(kHeadDim)});
    const auto gamma = query_gamma();
    std::copy(gamma.begin(), gamma.end(), q_weight.data<float>());

    std::vector<ov::Tensor> inputs{random(ov::element::f32, {kBatch, kTokens, kHeads, kHeadDim}, -1, 1),
                                   random(ov::element::f32, keys_shape, -1, 2),
                                   rope_table(false),
                                   rope_table(true),
                                   q_weight,
                                   random(ov::element::f32, {kHeadDim}, 0.5, 4)};
    const auto zeros = [](const ov::element::Type& type, const ov::Shape& shape) {
        ov::Tensor tensor(type, shape);
        std::memset(tensor.data(), 0, tensor.get_byte_size());
        return tensor;
    };
    if (paged) {
        // One page per sequence.
        static_assert(kTokens <= 16, "the tokens of a sequence fit into a page");
        inputs.push_back(i32({0, 0}));
        inputs.push_back(i32({0, kTokens, 2 * kTokens}));
        inputs.push_back(i32({0, 1}));
        inputs.push_back(i32({0, 1, 2}));
        while (inputs.size() < compiled.inputs().size()) {
            const auto port = compiled.input(inputs.size());
            auto shape = port.get_partial_shape();
            shape[0] = static_cast<int64_t>(kBatch);
            inputs.push_back(zeros(port.get_element_type(), shape.to_shape()));
        }
    } else {
        inputs.push_back(zeros(ov::element::f32, {kBatch, 0, kHeadDim}));
        inputs.push_back(i32({kTokens, kTokens}));
        inputs.push_back(zeros(ov::element::f32, {kBatch, kKeyBlockSize - 1, kHeadDim}));
        inputs.push_back(zeros(ov::element::f32, {kBatch, 2 * kRotaryDim}));
    }
    return inputs;
}

// RMSNorm with the weight, then the rotate-half RoPE of the first kRotaryDim channels.
std::vector<float> norm_and_rope(const float* row, const float* weight, const float* cos, const float* sin) {
    float sum = 0.0f;
    for (int64_t d = 0; d < kHeadDim; ++d) {
        sum += row[d] * row[d];
    }
    const float inv_rms = 1.0f / std::sqrt(sum / kHeadDim + kEpsilon);
    std::vector<float> out(kHeadDim);
    for (int64_t d = 0; d < kHeadDim; ++d) {
        out[d] = row[d] * inv_rms * weight[d];
    }
    constexpr int64_t half = kRotaryDim / 2;
    for (int64_t j = 0; j < half; ++j) {
        const float x0 = out[j];
        const float x1 = out[j + half];
        out[j] = x0 * cos[j] - x1 * sin[j];
        out[j + half] = x1 * cos[j + half] + x0 * sin[j + half];
    }
    return out;
}

// The blocks every token of every sequence selects among the complete key blocks up to it, in ascending order.
std::vector<std::vector<int32_t>> reference_selection(const std::vector<ov::Tensor>& inputs) {
    const auto* query = inputs[0].data<const float>();
    const auto* keys = inputs[1].data<const float>();
    const auto* cos = inputs[2].data<const float>();
    const auto* sin = inputs[3].data<const float>();
    const auto* q_weight = inputs[4].data<const float>();
    const auto* k_weight = inputs[5].data<const float>();

    std::vector<std::vector<int32_t>> selected;
    for (size_t b = 0; b < kBatch; ++b) {
        std::vector<std::vector<float>> blocks;
        for (size_t l = 0; l < kTokens; ++l) {
            const size_t token = b * kTokens + l;
            if ((l + 1) % kKeyBlockSize == 0) {
                const size_t start = token + 1 - kKeyBlockSize;
                std::vector<float> mean(kHeadDim, 0.0f);
                for (size_t i = start; i <= token; ++i) {
                    for (int64_t d = 0; d < kHeadDim; ++d) {
                        mean[d] += keys[i * kHeadDim + d] / kKeyBlockSize;
                    }
                }
                blocks.push_back(norm_and_rope(mean.data(), k_weight, cos + start * kRotaryDim, sin + start * kRotaryDim));
            }
            std::vector<float> scores(blocks.size(), 0.0f);
            for (int64_t h = 0; h < kHeads; ++h) {
                const auto q = norm_and_rope(query + (token * kHeads + h) * kHeadDim, q_weight, cos + token * kRotaryDim, sin + token * kRotaryDim);
                for (size_t i = 0; i < blocks.size(); ++i) {
                    scores[i] += std::max(0.0f, std::inner_product(q.begin(), q.end(), blocks[i].begin(), 0.0f));
                }
            }
            std::vector<int32_t> ids(blocks.size());
            std::iota(ids.begin(), ids.end(), 0);
            std::stable_sort(ids.begin(), ids.end(), [&](int32_t lhs, int32_t rhs) {
                return scores[lhs] > scores[rhs];
            });
            ids.resize(std::min<size_t>(ids.size(), kTopK));
            std::sort(ids.begin(), ids.end());
            selected.push_back(ids);
        }
    }
    return selected;
}

class QSAIndexerFP16Fusion : public testing::TestWithParam<bool> {};

TEST_P(QSAIndexerFP16Fusion, FusesQueryAndMatchesReference) {
    const bool paged = GetParam();
    ov::Core core;
    ov::CompiledModel compiled;
    ASSERT_NO_THROW(compiled = core.compile_model(make_model(paged), ov::test::utils::DEVICE_GPU, ov::hint::inference_precision(ov::element::f16)));
    EXPECT_EQ(compiled.get_property(ov::hint::inference_precision), ov::element::f16);

    size_t indexers = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ops()) {
        const auto type = op->get_rt_info().at(ov::exec_model_info::LAYER_TYPE).as<std::string>();
        indexers += type == (paged ? "paged_qsa_indexer" : "qsa_indexer");
        // Neither the query RMSNorm nor the RoPE is left in front of the indexer. Reductions are not checked: the dense
        // fusion adds a ReduceMax to size the block-key cache, and the GPU indexer does not compile without the norm.
        EXPECT_NE(type, "rms");
        EXPECT_NE(type, "RoPE");
    }
    EXPECT_EQ(indexers, 1);

    auto request = compiled.create_infer_request();
    const auto inputs = make_inputs(compiled, paged);
    for (size_t i = 0; i < inputs.size(); ++i) {
        request.set_input_tensor(i, inputs[i]);
    }
    request.infer();
    const auto indices = request.get_output_tensor(0);
    const auto counts = request.get_output_tensor(1);
    ASSERT_EQ(indices.get_size(), kBatch * kTokens * kTopK);
    ASSERT_EQ(counts.get_size(), kBatch * kTokens);

    const auto expected = reference_selection(inputs);
    for (size_t token = 0; token < expected.size(); ++token) {
        const auto* first = indices.data<const int32_t>() + token * kTopK;
        const auto count = counts.data<const int32_t>()[token];
        ASSERT_EQ(count, static_cast<int32_t>(expected[token].size())) << "token " << token;
        EXPECT_EQ(std::vector<int32_t>(first, first + count), expected[token]) << "token " << token;
    }
}

INSTANTIATE_TEST_SUITE_P(smoke_GPU, QSAIndexerFP16Fusion, testing::Bool(), [](const testing::TestParamInfo<bool>& info) {
    return info.param ? "Paged" : "Dense";
});

}  // namespace
