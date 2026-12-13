// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "partitioning/patterns/pre_compute.hpp"

#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/op/ops.hpp"
#include "orc.hpp"

namespace {

std::shared_ptr<ov::Model> make_longrope_v5_model(const std::vector<float>& short_factor_values,
                                                  const std::vector<float>& long_factor_values,
                                                  const std::vector<float>& multiply_values,
                                                  const std::vector<float>& power_values,
                                                  int32_t cond_offset = 1,
                                                  bool with_broadcast = true) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 2});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 4});

    auto short_factor =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{short_factor_values.size()}, short_factor_values);
    auto long_factor =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{long_factor_values.size()}, long_factor_values);
    auto multiply_const =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{multiply_values.size()}, multiply_values);
    auto power_const = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{power_values.size()}, power_values);

    auto reduce_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1});
    auto red_max = std::make_shared<ov::op::v1::ReduceMax>(position_ids, reduce_axes, false);
    auto offset_i32 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {cond_offset});
    auto add = std::make_shared<ov::op::v1::Add>(red_max, offset_i32);
    auto max_pos = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {4});
    auto greater = std::make_shared<ov::op::v1::Greater>(add, max_pos);

    auto select = std::make_shared<ov::op::v1::Select>(greater, long_factor, short_factor);
    auto multiply = std::make_shared<ov::op::v1::Multiply>(select, multiply_const);
    auto power = std::make_shared<ov::op::v1::Power>(multiply, power_const);

    auto unsqueeze_axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto unsqueeze_axis1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze_axis2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
    auto unsq0 = std::make_shared<ov::op::v0::Unsqueeze>(power, unsqueeze_axis0);
    auto unsq1 = std::make_shared<ov::op::v0::Unsqueeze>(unsq0, unsqueeze_axis2);

    ov::Output<ov::Node> frequency_input = unsq1;
    if (with_broadcast) {
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(data);
        auto gather_idx0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto gather = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx0, axis0);
        auto seq_len = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {short_factor_values.size()});
        auto rotary_dims = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto concat_1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather, seq_len, rotary_dims}, 0);
        frequency_input = std::make_shared<ov::op::v3::Broadcast>(unsq1, concat_1);
    }

    auto pos_unsq = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsqueeze_axis1);
    auto pos_fp32 = std::make_shared<ov::op::v0::Convert>(pos_unsq, ov::element::f32);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(frequency_input, pos_fp32);

    auto transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, transpose_order);
    auto concat_2 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1);

    auto sin = std::make_shared<ov::op::v0::Sin>(concat_2);
    auto cos = std::make_shared<ov::op::v0::Cos>(concat_2);

    sin->set_friendly_name("sin_out");
    cos->set_friendly_name("cos_out");

    auto sin_res = std::make_shared<ov::op::v0::Result>(sin);
    auto cos_res = std::make_shared<ov::op::v0::Result>(cos);
    return std::make_shared<ov::Model>(
        ov::ResultVector{sin_res, cos_res},
        with_broadcast ? ov::ParameterVector{data, position_ids} : ov::ParameterVector{position_ids},
        "longrope_v5_test_model");
}

// Builds a minimal model matching the older LongRopePatternPhi: the Select picks
// between two ready-made inverse-frequency constants on
// max(position_ids) + 1 <= original_max_position_embeddings.
std::shared_ptr<ov::Model> make_longrope_phi_model(const std::vector<float>& inv_freq_short_values,
                                                   const std::vector<float>& inv_freq_long_values,
                                                   int32_t context_limit,
                                                   int32_t cond_offset = 1,
                                                   bool with_broadcast = true) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 2});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 4});

    auto inv_freq_short =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{inv_freq_short_values.size()}, inv_freq_short_values);
    auto inv_freq_long =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{inv_freq_long_values.size()}, inv_freq_long_values);

    auto reduce_axes = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 1});
    auto red_max = std::make_shared<ov::op::v1::ReduceMax>(position_ids, reduce_axes, false);
    auto offset_i32 = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {cond_offset});
    auto add = std::make_shared<ov::op::v1::Add>(red_max, offset_i32);
    auto limit = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {context_limit});
    auto leq = std::make_shared<ov::op::v1::LessEqual>(add, limit);

    auto select = std::make_shared<ov::op::v1::Select>(leq, inv_freq_short, inv_freq_long);

    auto unsqueeze_axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto unsqueeze_axis1 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze_axis2 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
    auto unsq0 = std::make_shared<ov::op::v0::Unsqueeze>(select, unsqueeze_axis0);
    auto unsq1 = std::make_shared<ov::op::v0::Unsqueeze>(unsq0, unsqueeze_axis2);

    ov::Output<ov::Node> frequency_input = unsq1;
    if (with_broadcast) {
        auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(data);
        auto gather_idx0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
        auto axis0 = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
        auto gather = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx0, axis0);
        auto seq_len = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {inv_freq_short_values.size()});
        auto rotary_dims = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
        auto concat_1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather, seq_len, rotary_dims}, 0);
        frequency_input = std::make_shared<ov::op::v3::Broadcast>(unsq1, concat_1);
    }

    auto pos_unsq = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsqueeze_axis1);
    auto pos_fp32 = std::make_shared<ov::op::v0::Convert>(pos_unsq, ov::element::f32);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(frequency_input, pos_fp32);

    auto transpose_order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, transpose_order);
    auto concat_2 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1);

    auto sin = std::make_shared<ov::op::v0::Sin>(concat_2);
    auto cos = std::make_shared<ov::op::v0::Cos>(concat_2);

    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(sin), std::make_shared<ov::op::v0::Result>(cos)},
        with_broadcast ? ov::ParameterVector{data, position_ids} : ov::ParameterVector{position_ids},
        "longrope_phi_test_model");
}

// Builds a minimal RoPE model matching RopePatternLLama2.
// When with_concat2=true (LLama2 style): Transpose → Concat_2 → Sin/Cos, duplicate_freqs=true.
// When with_concat2=false (GPT style):   Transpose → Sin/Cos directly, duplicate_freqs=false.
std::shared_ptr<ov::Model> make_rope_model(bool with_concat2) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 4});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});

    // inv_freq: constant [1, half_dim=2, 1]
    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 1}, {0.5f, 0.1f});

    // ShapeOf → Gather(batch dim) → Concat_1 (broadcast target shape)
    auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(data);
    auto gather_idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
    auto ndims_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
    auto one_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto concat_1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather, ndims_const, one_const}, 0);

    // Broadcast inv_freq to [1,2,1], MatMul with position_ids → Transpose
    auto broadcast = std::make_shared<ov::op::v3::Broadcast>(inv_freq, concat_1);
    auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsq_axis);
    auto convert = std::make_shared<ov::op::v0::Convert>(unsqueeze, ov::element::f32);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(broadcast, convert);  // [1,2,4]
    auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, perm);  // [1,4,2]

    // Sin/Cos either via Concat_2 (LLama2's torch.cat([freqs, freqs], -1), i.e. transpose
    // concatenated with itself) or directly (GPT)
    ov::Output<ov::Node> sin_cos_input = transpose->output(0);
    if (with_concat2) {
        sin_cos_input = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1)->output(0);
    }

    auto sin = std::make_shared<ov::op::v0::Sin>(sin_cos_input);
    auto cos = std::make_shared<ov::op::v0::Cos>(sin_cos_input);

    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(sin), std::make_shared<ov::op::v0::Result>(cos)},
        ov::ParameterVector{data, position_ids},
        with_concat2 ? "llama2_rope_test_model" : "gpt_rope_test_model");
}

// Builds a Gemma 4-style model with hybrid attention, it has multiple independent RoPE blocks.
// `result_order`, as (block index, is_cos) pairs, lets a test pick a non-default Results
// ordering; empty means the natural per-block (sin_i, cos_i) grouping.
std::shared_ptr<ov::Model> make_multi_rope_model(const std::vector<std::vector<float>>& inv_freqs,
                                                 const std::vector<std::pair<size_t, bool>>& result_order = {}) {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 4});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});

    // Shared shape-compute chain (ShapeOf->Gather->Concat_1).
    auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(data);
    auto gather_idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
    auto ndims_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
    auto one_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto concat_1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather, ndims_const, one_const}, 0);

    // Shared position_ids branch (Unsqueeze->Convert).
    auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsq_axis);
    auto convert = std::make_shared<ov::op::v0::Convert>(unsqueeze, ov::element::f32);

    std::vector<ov::Output<ov::Node>> sin_outs(inv_freqs.size());
    std::vector<ov::Output<ov::Node>> cos_outs(inv_freqs.size());
    for (size_t i = 0; i < inv_freqs.size(); ++i) {
        const auto& freqs = inv_freqs[i];
        auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, freqs.size(), 1}, freqs);

        auto broadcast = std::make_shared<ov::op::v3::Broadcast>(inv_freq, concat_1);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(broadcast, convert);  // [1, freqs.size(), 4]
        auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1});
        auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, perm);  // [1, 4, freqs.size()]

        auto concat_2 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1);

        auto sin = std::make_shared<ov::op::v0::Sin>(concat_2);
        auto cos = std::make_shared<ov::op::v0::Cos>(concat_2);
        sin->set_friendly_name("sin_" + std::to_string(i));
        cos->set_friendly_name("cos_" + std::to_string(i));

        sin_outs[i] = sin->output(0);
        cos_outs[i] = cos->output(0);
    }

    ov::ResultVector results;
    if (result_order.empty()) {
        for (size_t i = 0; i < inv_freqs.size(); ++i) {
            results.push_back(std::make_shared<ov::op::v0::Result>(sin_outs[i]));
            results.push_back(std::make_shared<ov::op::v0::Result>(cos_outs[i]));
        }
    } else {
        for (const auto& entry : result_order) {
            results.push_back(
                std::make_shared<ov::op::v0::Result>(entry.second ? cos_outs[entry.first] : sin_outs[entry.first]));
        }
    }

    return std::make_shared<ov::Model>(results, ov::ParameterVector{data, position_ids}, "multi_rope_test_model");
}

// A model with one full RoPE block (Sin+Cos) plus a second, independent Cos with no Sin partner.
std::shared_ptr<ov::Model> make_rope_model_with_lone_cos(const std::vector<float>& paired_freqs,
                                                         const std::vector<float>& lone_cos_freqs) {
    auto model = make_multi_rope_model({paired_freqs, lone_cos_freqs});

    // Drop the second block's Sin result, turning it into a Cos-only chain.
    auto results = model->get_results();
    model->remove_result(results[2]);  // sin_1
    return model;
}

// Same as make_rope_model(/*with_concat2=*/true), but the Concat's 2nd input is zeros instead
// of a duplicate of the transpose output - e.g. partial-rotary models that pad rather than
// duplicate. The matcher must not mistake this for freq duplication.
std::shared_ptr<ov::Model> make_rope_model_non_duplicating_concat() {
    auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4, 4});
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});

    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 1}, {0.5f, 0.1f});

    auto shape_of = std::make_shared<ov::op::v3::ShapeOf>(data);
    auto gather_idx = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0});
    auto gather_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0});
    auto gather = std::make_shared<ov::op::v8::Gather>(shape_of, gather_idx, gather_axis);
    auto ndims_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2});
    auto one_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto concat_1 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{gather, ndims_const, one_const}, 0);

    auto broadcast = std::make_shared<ov::op::v3::Broadcast>(inv_freq, concat_1);
    auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsq_axis);
    auto convert = std::make_shared<ov::op::v0::Convert>(unsqueeze, ov::element::f32);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(broadcast, convert);
    auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, perm);

    auto zeros = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4, 2}, std::vector<float>(8, 0.f));
    auto concat_2 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, zeros}, -1);

    auto sin = std::make_shared<ov::op::v0::Sin>(concat_2);
    auto cos = std::make_shared<ov::op::v0::Cos>(concat_2);

    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(sin), std::make_shared<ov::op::v0::Result>(cos)},
        ov::ParameterVector{data, position_ids},
        "non_duplicating_concat_rope_test_model");
}

// Builds a RoPE model matching make_rope_model's two flavours, but where inv_freq is
// already exported pre-broadcast to its final [1, half_dim, 1] shape, with no live
// Broadcast node (and no ShapeOf->Gather->Concat shape-compute chain feeding it) - as
// seen e.g. on Qwen3, where the exporter folds the broadcast away.
std::shared_ptr<ov::Model> make_rope_model_no_broadcast(bool with_concat2,
                                                        const ov::element::Type& precision = ov::element::f32) {
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});

    // inv_freq already shaped as if Broadcast had run: [1, half_dim=2, 1]
    auto inv_freq = ov::op::v0::Constant::create(precision, ov::Shape{1, 2, 1}, {0.5f, 0.1f});

    auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsq_axis);
    auto convert = std::make_shared<ov::op::v0::Convert>(unsqueeze, precision);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(inv_freq, convert);  // [1,2,4]
    auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, perm);  // [1,4,2]

    ov::Output<ov::Node> sin_cos_input = transpose->output(0);
    if (with_concat2) {
        sin_cos_input = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1)->output(0);
    }

    auto sin = std::make_shared<ov::op::v0::Sin>(sin_cos_input);
    auto cos = std::make_shared<ov::op::v0::Cos>(sin_cos_input);

    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(sin), std::make_shared<ov::op::v0::Result>(cos)},
        ov::ParameterVector{position_ids},
        with_concat2 ? "llama2_rope_no_broadcast_test_model" : "gpt_rope_no_broadcast_test_model");
}

// Same as make_rope_model_no_broadcast(/*with_concat2=*/true), but inv_freq has a real (non-
// singleton) leading batch dim - a shape the "no live Broadcast" fallback never validates.
// Without a validity check, the rewrite would flatten this into the frequency axis and
// silently corrupt the LUT's shape, so the matcher must leave Sin/Cos untouched instead.
std::shared_ptr<ov::Model> make_rope_model_no_broadcast_extra_batch_dim() {
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::Shape{1, 4});

    // inv_freq shaped [2, 2, 1] - batch=2, not the expected singleton batch dim.
    auto inv_freq = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 2, 1}, {0.5f, 0.1f, 0.5f, 0.1f});

    auto unsq_axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(position_ids, unsq_axis);
    auto convert = std::make_shared<ov::op::v0::Convert>(unsqueeze, ov::element::f32);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(inv_freq, convert);  // [2,2,4]
    auto perm = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, perm);  // [2,4,2]

    auto concat_2 = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1);

    auto sin = std::make_shared<ov::op::v0::Sin>(concat_2);
    auto cos = std::make_shared<ov::op::v0::Cos>(concat_2);

    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(sin), std::make_shared<ov::op::v0::Result>(cos)},
        ov::ParameterVector{position_ids},
        "llama2_rope_no_broadcast_extra_batch_dim_test_model");
}

namespace pc = ov::npuw::patterns::pre_compute;

std::shared_ptr<ov::Model> make_rope_position_reshape_model(const ov::Shape& position_shape,
                                                            const std::vector<int64_t>& reshape_pattern,
                                                            bool special_zero,
                                                            const std::vector<float>& inv_freq_values) {
    auto position_ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, position_shape);
    auto shape = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{reshape_pattern.size()}, reshape_pattern);
    auto reshape = std::make_shared<ov::op::v1::Reshape>(position_ids, shape, special_zero);
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {1});
    auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(reshape, axis);
    auto convert = std::make_shared<ov::op::v0::Convert>(unsqueeze, ov::element::f32);
    auto inv_freq =
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, inv_freq_values.size(), 1}, inv_freq_values);
    auto matmul = std::make_shared<ov::op::v0::MatMul>(inv_freq, convert);
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, {0, 2, 1});
    auto transpose = std::make_shared<ov::op::v1::Transpose>(matmul, order);
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose, transpose}, -1);
    auto sin = std::make_shared<ov::op::v0::Sin>(concat);
    auto cos = std::make_shared<ov::op::v0::Cos>(concat);
    return std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(sin), std::make_shared<ov::op::v0::Result>(cos)},
        ov::ParameterVector{position_ids});
}

std::shared_ptr<ov::Model> make_rope_cache_reference(const std::shared_ptr<ov::Model>& original,
                                                     const std::vector<size_t>& row_widths,
                                                     const std::vector<std::pair<size_t, size_t>>& result_pairs = {}) {
    auto retained = original->clone();
    auto parameters = retained->get_parameters();
    ov::OutputVector outputs;
    for (const auto& result : retained->get_results()) {
        outputs.push_back(result->input_value(0));
    }
    for (size_t i = 0; i < row_widths.size(); ++i) {
        const auto indices = result_pairs.empty() ? std::make_pair(2 * i, 2 * i + 1) : result_pairs.at(i);
        const ov::Shape rows_shape{1, original->get_output_shape(indices.first)[1], row_widths[i]};
        for (const bool is_cos : {true, false}) {
            const size_t index = is_cos ? indices.second : indices.first;
            const auto trig = original->get_results()[index]->input_value(0);
            const auto name = std::string(is_cos ? pc::rope_cos_prefix : pc::rope_sin_prefix) + std::to_string(i);
            auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, rows_shape);
            input->set_friendly_name(name);
            input->output(0).set_names({name});
            parameters.push_back(input);
            std::shared_ptr<ov::Node> output = input;
            if (trig.get_element_type() == ov::element::f32) {
                output = std::make_shared<ov::op::v0::Convert>(input, ov::element::f32);
                output->output(0).set_names(trig.get_names());
            } else {
                auto names = trig.get_names();
                names.insert(name);
                input->output(0).set_names(names);
            }
            output->set_friendly_name(trig.get_node()->get_friendly_name());
            outputs[index] = output;
        }
    }
    ov::ResultVector results;
    for (size_t i = 0; i < outputs.size(); ++i) {
        auto result = std::make_shared<ov::op::v0::Result>(outputs[i]);
        result->set_friendly_name(original->get_results()[i]->get_friendly_name());
        results.push_back(result);
    }
    return std::make_shared<ov::Model>(results, parameters);
}

class RopeCacheTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        pass = manager.register_pass<pc::RopeCache>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        ASSERT_EQ(pass->blocks().size(), expected_blocks.size());
        for (size_t i = 0; i < expected_blocks.size(); ++i) {
            EXPECT_EQ(pass->blocks()[i], expected_blocks[i]);
            EXPECT_EQ(pass->blocks()[i].row_width(), expected_blocks[i].row_width());
        }
    }

    void expect_cache(const std::vector<std::vector<float>>& inv_freqs,
                      bool duplicate = true,
                      const std::vector<std::vector<float>>& long_freqs = {},
                      const std::vector<std::pair<size_t, size_t>>& result_pairs = {}) {
        model->get_parameters().back()->output(0).set_names({"position_ids"});
        size_t tensor_index = 0;
        for (const auto& node : model->get_ordered_ops()) {
            for (auto output : node->outputs()) {
                if (output.get_names().empty()) {
                    output.set_names({"rope_original_" + std::to_string(tensor_index)});
                }
                ++tensor_index;
            }
        }
        std::vector<size_t> row_widths;
        for (size_t i = 0; i < inv_freqs.size(); ++i) {
            expected_blocks.push_back({"npuw_rope_cos_" + std::to_string(i),
                                       "npuw_rope_sin_" + std::to_string(i),
                                       "position_ids",
                                       inv_freqs[i],
                                       long_freqs.empty() ? std::vector<float>{} : long_freqs.at(i),
                                       duplicate});
            row_widths.push_back(inv_freqs[i].size() * (duplicate ? 2 : 1));
        }
        model_ref = make_rope_cache_reference(model, row_widths, result_pairs);
        comparator.enable(FunctionsComparator::TENSOR_NAMES);
    }

    std::shared_ptr<pc::RopeCache> pass;
    std::vector<ov::npuw::rope::BlockDesc> expected_blocks;
};

class RopeCachePositionReshapeTest : public RopeCacheTest {
protected:
    void SetUp() override {
        RopeCacheTest::SetUp();
        inv_freq_values.resize(48);
        for (size_t k = 0; k < inv_freq_values.size(); ++k) {
            inv_freq_values[k] = std::pow(10000.0f, -static_cast<float>(k) / inv_freq_values.size());
        }
    }

    void expect_cache() {
        RopeCacheTest::expect_cache({inv_freq_values});
    }

    std::vector<float> inv_freq_values;
};

class RopeCacheIdentityPositionReshapeTest : public RopeCachePositionReshapeTest,
                                             public testing::WithParamInterface<bool> {};

TEST_P(RopeCacheIdentityPositionReshapeTest, RopeCacheTransformsLLama2PatternWithIdentityPositionReshape) {
    const bool special_zero = GetParam();
    const std::vector<int64_t> shape = special_zero ? std::vector<int64_t>{0, 0} : std::vector<int64_t>{1, 4};
    model = make_rope_position_reshape_model({1, 4}, shape, special_zero, inv_freq_values);
    expect_cache();
}

INSTANTIATE_TEST_SUITE_P(RopeCache,
                         RopeCacheIdentityPositionReshapeTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "SpecialZero" : "ExplicitShape";
                         });

TEST_F(RopeCachePositionReshapeTest, RopeCacheLeavesNonIdentityPositionReshapeUntouched) {
    model = make_rope_position_reshape_model({2, 2}, {1, 4}, false, inv_freq_values);
}

class RopeCacheOutputShapeTest : public RopeCacheTest {};

TEST_F(RopeCacheOutputShapeTest, DynamicSequenceStaysDynamic) {
    model = make_rope_model_no_broadcast(true);
    model->get_parameters()[0]->set_partial_shape(ov::PartialShape{1, ov::Dimension::dynamic()});
    model->validate_nodes_and_infer_types();
}

TEST_F(RopeCacheOutputShapeTest, NonSingletonBatchIsNotRewritten) {
    model = make_rope_model_no_broadcast(true);
    model->get_parameters()[0]->set_partial_shape(ov::Shape{2, 4});
    model->validate_nodes_and_infer_types();
}

TEST_F(RopeCacheOutputShapeTest, WrongRowWidthIsNotRewritten) {
    model = make_rope_model_no_broadcast(true);
    const auto concat = ov::as_type_ptr<ov::op::v0::Concat>(
        model->get_results()[0]->input_value(0).get_node()->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(concat);
    concat->set_axis(1);
    model->validate_nodes_and_infer_types();
}

std::shared_ptr<ov::Model> make_longrope_no_broadcast_model(bool v5) {
    return v5 ? make_longrope_v5_model({1.0f, 2.0f}, {4.0f, 5.0f}, {0.5f, 1.0f}, {2.0f}, 1, false)
              : make_longrope_phi_model({0.5f, 0.25f}, {0.1f, 0.05f}, 4096, 1, false);
}

std::shared_ptr<ov::op::v0::Concat> get_longrope_frequency_concat(const std::shared_ptr<ov::Model>& model) {
    return ov::as_type_ptr<ov::op::v0::Concat>(
        model->get_results()[0]->input_value(0).get_node()->input_value(0).get_node_shared_ptr());
}

void set_longrope_transpose_order(const std::shared_ptr<ov::Model>& model,
                                  const ov::element::Type& type,
                                  const std::vector<int64_t>& order) {
    auto concat = get_longrope_frequency_concat(model);
    ASSERT_TRUE(concat);
    auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(concat->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(transpose);
    transpose->input(1).replace_source_output(ov::op::v0::Constant::create(type, ov::Shape{3}, order));
    model->validate_nodes_and_infer_types();
}

class LongRopeCacheTest : public RopeCacheTest {
protected:
    void expect_cache(const std::vector<float>& short_freq, const std::vector<float>& long_freq) {
        RopeCacheTest::expect_cache({short_freq}, true, {long_freq});
    }
};

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopeV5Pattern) {
    model = make_longrope_v5_model({1.0f, 2.0f}, {4.0f, 5.0f}, {0.5f, 1.0f}, {2.0f});
    expect_cache({0.25f, 4.0f}, {4.0f, 25.0f});
}

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopePhiPattern) {
    model = make_longrope_phi_model({0.5f, 0.25f}, {0.1f, 0.05f}, /*context_limit=*/4096);
    expect_cache({0.5f, 0.25f}, {0.1f, 0.05f});
}

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopeV5PatternWithoutBroadcastChain) {
    model = make_longrope_v5_model(std::vector<float>(48, 1.0f),
                                   std::vector<float>(48, 4.0f),
                                   std::vector<float>(48, 0.5f),
                                   {2.0f},
                                   /*cond_offset=*/1,
                                   /*with_broadcast=*/false);
    EXPECT_EQ(model->get_output_shape(0), (ov::Shape{1, 4, 96}));
    expect_cache(std::vector<float>(48, 0.25f), std::vector<float>(48, 4.0f));
}

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopePhiPatternWithoutBroadcastChain) {
    model = make_longrope_no_broadcast_model(false);
    EXPECT_EQ(model->get_output_shape(0), (ov::Shape{1, 4, 4}));
    expect_cache({0.5f, 0.25f}, {0.1f, 0.05f});
}

class LongRopeCacheVariantTest : public LongRopeCacheTest, public testing::WithParamInterface<bool> {};

TEST_P(LongRopeCacheVariantTest, ExtractsContextLimitWithDynamicSequenceWithoutCachingRows) {
    model = make_longrope_no_broadcast_model(GetParam());
    model->get_parameters()[0]->set_partial_shape(ov::PartialShape{1, ov::Dimension::dynamic()});
    model->validate_nodes_and_infer_types();
    ASSERT_TRUE(model->get_output_partial_shape(0).is_dynamic());
    ASSERT_TRUE(model->get_output_partial_shape(1).is_dynamic());
    EXPECT_EQ(pc::extract_longrope_context_limit(model), std::optional<uint64_t>{GetParam() ? 4u : 4096u});
}

TEST_P(LongRopeCacheVariantTest, RopeCacheLeavesLongRopeNonDuplicatingConcatUntouched) {
    model = make_longrope_no_broadcast_model(GetParam());
    auto concat = get_longrope_frequency_concat(model);
    ASSERT_TRUE(concat);
    ASSERT_EQ(concat->input_value(0).get_shape(), (ov::Shape{1, 4, 2}));
    auto zeros = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4, 2}, std::vector<float>(8, 0.0f));
    concat->input(1).replace_source_output(zeros);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_FALSE(pc::extract_longrope_context_limit(model).has_value());
}

TEST_P(LongRopeCacheVariantTest, RopeCacheLeavesLongRopeTransposedAWithoutBroadcastUntouched) {
    model = make_longrope_no_broadcast_model(GetParam());
    auto concat = get_longrope_frequency_concat(model);
    ASSERT_TRUE(concat);
    auto transpose = ov::as_type_ptr<ov::op::v1::Transpose>(concat->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(transpose);
    auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(transpose->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(matmul);
    auto pos_unsqueeze =
        ov::as_type_ptr<ov::op::v0::Unsqueeze>(matmul->input_value(1).get_node()->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(pos_unsqueeze);
    model->get_parameters()[0]->set_partial_shape(ov::Shape{1, 2});
    pos_unsqueeze->input(1).replace_source_output(ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}));
    matmul->set_transpose_a(true);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_EQ(matmul->get_input_shape(0), (ov::Shape{1, 2, 1}));
    EXPECT_EQ(model->get_output_shape(0), (ov::Shape{1, 1, 2}));
    EXPECT_EQ(model->get_output_shape(1), (ov::Shape{1, 1, 2}));
    EXPECT_FALSE(pc::extract_longrope_context_limit(model).has_value());
}

INSTANTIATE_TEST_SUITE_P(LongRope,
                         LongRopeCacheVariantTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "V5" : "Phi";
                         });

using LongRopeAxisParams = std::tuple<bool, int64_t>;
class LongRopeCacheConcatAxisTest : public LongRopeCacheTest, public testing::WithParamInterface<LongRopeAxisParams> {};

TEST_P(LongRopeCacheConcatAxisTest, RopeCacheLeavesLongRopeWrongConcatAxisUntouched) {
    const auto [v5, axis] = GetParam();
    model = make_longrope_no_broadcast_model(v5);
    auto concat = get_longrope_frequency_concat(model);
    ASSERT_TRUE(concat);
    ASSERT_EQ(concat->input_value(0), concat->input_value(1));
    concat->set_axis(axis);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    const auto output_shape = axis == 0 ? ov::Shape{2, 4, 2} : ov::Shape{1, 8, 2};
    EXPECT_EQ(model->get_output_shape(0), output_shape);
    EXPECT_EQ(model->get_output_shape(1), output_shape);
    EXPECT_FALSE(pc::extract_longrope_context_limit(model).has_value());
}

INSTANTIATE_TEST_SUITE_P(LongRope,
                         LongRopeCacheConcatAxisTest,
                         testing::Combine(testing::Bool(), testing::Values(0, 1)),
                         [](const testing::TestParamInfo<LongRopeAxisParams>& info) {
                             return std::string(std::get<0>(info.param) ? "V5" : "Phi") + "_Axis" +
                                    std::to_string(std::get<1>(info.param));
                         });

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopeV5PositiveLastConcatAxisWithoutBroadcastChain) {
    model = make_longrope_no_broadcast_model(true);
    auto concat = get_longrope_frequency_concat(model);
    ASSERT_TRUE(concat);
    concat->set_axis(2);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_EQ(pc::extract_longrope_context_limit(model), std::optional<uint64_t>{4u});
    expect_cache({0.25f, 4.0f}, {4.0f, 25.0f});
}

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopeV5SingleFrequencyAndQueryWithoutBroadcastChain) {
    model = make_longrope_v5_model({1.0f}, {4.0f}, {0.5f}, {2.0f}, 1, false);
    model->get_parameters()[0]->set_partial_shape(ov::Shape{1, 1});
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_EQ(model->get_output_shape(0), (ov::Shape{1, 1, 2}));
    EXPECT_EQ(pc::extract_longrope_context_limit(model), std::optional<uint64_t>{4u});
    expect_cache({0.25f}, {4.0f});
}

TEST_F(LongRopeCacheTest, RopeCacheTransformsLongRopeV5I32TransposeOrderWithoutBroadcastChain) {
    model = make_longrope_no_broadcast_model(true);
    ASSERT_NO_THROW(set_longrope_transpose_order(model, ov::element::i32, {0, 2, 1}));
    EXPECT_EQ(pc::extract_longrope_context_limit(model), std::optional<uint64_t>{4u});
    expect_cache({0.25f, 4.0f}, {4.0f, 25.0f});
}

using LongRopeSizeParams = std::tuple<bool, size_t>;
class LongRopeCacheTransposeTest : public LongRopeCacheTest, public testing::WithParamInterface<LongRopeSizeParams> {};

TEST_P(LongRopeCacheTransposeTest, RopeCacheLeavesLongRopeIdentityTransposeUntouched) {
    const auto [v5, sequence_length] = GetParam();
    model = make_longrope_no_broadcast_model(v5);
    model->get_parameters()[0]->set_partial_shape(ov::Shape{1, sequence_length});
    ASSERT_NO_THROW(set_longrope_transpose_order(model, ov::element::i64, {0, 1, 2}));
    EXPECT_EQ(model->get_output_shape(0), (ov::Shape{1, 2, 2 * sequence_length}));
    EXPECT_EQ(model->get_output_shape(1), (ov::Shape{1, 2, 2 * sequence_length}));
    EXPECT_FALSE(pc::extract_longrope_context_limit(model).has_value());
}

INSTANTIATE_TEST_SUITE_P(LongRope,
                         LongRopeCacheTransposeTest,
                         testing::Combine(testing::Bool(), testing::Values(4u, 2u)),
                         [](const testing::TestParamInfo<LongRopeSizeParams>& info) {
                             return std::string(std::get<0>(info.param) ? "V5" : "Phi") + "_Sequence" +
                                    std::to_string(std::get<1>(info.param));
                         });

TEST(PreComputeTest, ExtractLongRopeContextLimitWithoutBroadcastChain) {
    namespace pc = ov::npuw::patterns::pre_compute;

    auto v5 = make_longrope_v5_model({1.0f, 2.0f},
                                     {4.0f, 5.0f},
                                     {0.5f, 1.0f},
                                     {2.0f},
                                     /*cond_offset=*/1,
                                     /*with_broadcast=*/false);
    EXPECT_EQ(pc::extract_longrope_context_limit(v5), std::optional<uint64_t>{4u});

    auto phi = make_longrope_phi_model({0.5f, 0.25f},
                                       {0.1f, 0.05f},
                                       /*context_limit=*/4096,
                                       /*cond_offset=*/1,
                                       /*with_broadcast=*/false);
    EXPECT_EQ(pc::extract_longrope_context_limit(phi), std::optional<uint64_t>{4096u});
}

class LongRopeCacheBatchTest : public LongRopeCacheTest, public testing::WithParamInterface<LongRopeSizeParams> {};

TEST_P(LongRopeCacheBatchTest, RopeCacheLeavesLongRopeNonSingletonBatchUntouched) {
    const auto [v5, frequency_count] = GetParam();
    const std::vector<float> short_values(2 * frequency_count, 0.5f);
    const std::vector<float> long_values(2 * frequency_count, 0.1f);
    model = v5 ? make_longrope_v5_model(short_values, long_values, short_values, {-1.0f}, 1, false)
               : make_longrope_phi_model(short_values, long_values, 4096, 1, false);
    const auto ops = model->get_ops();
    for (const auto& op : ops) {
        if (ov::is_type<ov::op::v0::MatMul>(op)) {
            // Bypass both optional Unsqueezes; the constants below already have [2, N, 1] shape.
            auto frequencies = op->input_value(0).get_node()->input_value(0).get_node()->input_value(0);
            op->input(0).replace_source_output(frequencies);
        }
        if (auto constant = ov::as_type_ptr<ov::op::v0::Constant>(op)) {
            if (constant->get_element_type() == ov::element::f32 &&
                constant->get_shape() == ov::Shape{2 * frequency_count}) {
                ov::replace_node(constant,
                                 ov::op::v0::Constant::create(ov::element::f32,
                                                              ov::Shape{2, frequency_count, 1},
                                                              constant->cast_vector<float>()));
            }
        }
    }
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    EXPECT_FALSE(pc::extract_longrope_context_limit(model).has_value());
}

INSTANTIATE_TEST_SUITE_P(LongRope,
                         LongRopeCacheBatchTest,
                         testing::Combine(testing::Bool(), testing::Values(1u, 2u)),
                         [](const testing::TestParamInfo<LongRopeSizeParams>& info) {
                             return std::string(std::get<0>(info.param) ? "V5" : "Phi") + "_Frequencies" +
                                    std::to_string(std::get<1>(info.param));
                         });

TEST(PreComputeTest, ExtractLongRopeContextLimitFromBothPatterns) {
    namespace pc = ov::npuw::patterns::pre_compute;

    auto v5 = make_longrope_v5_model({1.0f, 2.0f}, {4.0f, 5.0f}, {0.5f, 1.0f}, {2.0f});
    EXPECT_EQ(pc::extract_longrope_context_limit(v5), std::optional<uint64_t>{4u});

    auto phi = make_longrope_phi_model({0.5f, 0.25f}, {0.1f, 0.05f}, /*context_limit=*/4096);
    EXPECT_EQ(pc::extract_longrope_context_limit(phi), std::optional<uint64_t>{4096u});

    auto plain = make_rope_model(/*with_concat2=*/true);
    EXPECT_FALSE(pc::extract_longrope_context_limit(plain).has_value());
}

// The host re-evaluates the mode as max(position_ids) >= context_limit, which only
// matches the graph when the compared sum adds exactly 1. Anything else must be
// refused instead of silently binding the wrong coefficients.
TEST(PreComputeTest, RopeCacheRejectsUnexpectedConditionOffset) {
    namespace pc = ov::npuw::patterns::pre_compute;

    auto v5 = make_longrope_v5_model({1.0f, 2.0f}, {4.0f, 5.0f}, {0.5f, 1.0f}, {2.0f}, /*cond_offset=*/2);
    EXPECT_THROW(pc::extract_longrope_context_limit(v5), ov::AssertFailure);
    EXPECT_THROW(pc::RopeCache().run_on_model(v5), ov::AssertFailure);

    auto phi = make_longrope_phi_model({0.5f, 0.25f}, {0.1f, 0.05f}, /*context_limit=*/4096, /*cond_offset=*/0);
    EXPECT_THROW(pc::extract_longrope_context_limit(phi), ov::AssertFailure);
    EXPECT_THROW(pc::RopeCache().run_on_model(phi), ov::AssertFailure);
}

TEST(PreComputeTest, HostRopeSerializationRoundTrip) {
    using ov::npuw::orc::Stream;

    for (bool has_long : {true, false}) {
        ov::npuw::rope::HostRope src;
        src.blocks.push_back(
            {"npuw_rope_cos_0", "npuw_rope_sin_0", "position_ids", {0.5f, 0.25f}, {0.1f, 0.05f}, true});
        if (!has_long) {
            src.blocks[0].inv_freq_long = src.blocks[0].inv_freq;
        }
        src.resolve_long();

        std::stringstream ss;
        auto writer = Stream::writer(ss);
        writer & src;

        ov::npuw::rope::HostRope dst;
        auto reader = Stream::reader(ss);
        reader & dst;

        EXPECT_EQ(dst.has_long, src.has_long);
        EXPECT_EQ(dst.blocks, src.blocks);
        std::vector<ov::float16> cos(4), sin(4);
        const int64_t p = 32768;
        dst.blocks[0].compute_rows(&p, 1, has_long, cos.data(), sin.data());
        const auto& freq = has_long ? src.blocks[0].inv_freq_long : src.blocks[0].inv_freq;
        for (size_t k = 0; k < 4; ++k) {
            const float x = freq[k % 2] * static_cast<float>(p);
            EXPECT_NEAR(static_cast<float>(cos[k]), static_cast<float>(ov::float16(std::cos(x))), 1e-3f);
            EXPECT_NEAR(static_cast<float>(sin[k]), static_cast<float>(ov::float16(std::sin(x))), 1e-3f);
        }
    }
}

TEST(PreComputeTest, HostRopeSerializationRoundTripEmpty) {
    using ov::npuw::orc::Stream;

    ov::npuw::rope::HostRope src;
    std::stringstream ss;
    auto writer = Stream::writer(ss);
    writer & src;

    ov::npuw::rope::HostRope dst;
    dst.has_long = true;
    auto reader = Stream::reader(ss);
    reader & dst;

    EXPECT_TRUE(dst.blocks.empty());
    EXPECT_FALSE(dst.has_long);
}

TEST(PreComputeTest, HostRopeDeserializeRejectsMalformedDescriptors) {
    using ov::npuw::orc::Stream;

    const ov::npuw::rope::BlockDesc valid{"npuw_rope_cos_0",
                                          "npuw_rope_sin_0",
                                          "position_ids",
                                          {0.5f, 0.25f},
                                          {0.1f, 0.05f},
                                          true};
    for (size_t malformed = 0; malformed < 6; ++malformed) {
        ov::npuw::rope::HostRope src{{valid}, true};
        switch (malformed) {
        case 0:
            src.blocks[0].inv_freq.clear();
            break;
        case 1:
            src.blocks[0].inv_freq_long.push_back(1.0f);
            break;
        case 2:
            src.blocks[0].cos_input.clear();
            break;
        case 3:
            src.blocks[0].sin_input.clear();
            break;
        case 4:
            src.blocks[0].position_ids_input.clear();
            break;
        case 5:
            src.has_long = false;
            break;
        }
        std::stringstream ss;
        auto writer = Stream::writer(ss);
        writer & src;
        ov::npuw::rope::HostRope dst;
        auto reader = Stream::reader(ss);
        EXPECT_THROW(reader & dst, ov::AssertFailure) << malformed;
    }
}

TEST(PreComputeTest, RopeCacheThrowsOnMismatchedFactorSizesInLongRopeV5) {
    // multiply has scalar shape {1}: graph is valid by broadcast, but calculate_freq requires exact size match.
    auto model = make_longrope_v5_model({1.0f, 2.0f}, {4.0f, 5.0f}, {1.0f}, {1.0f});
    ov::npuw::patterns::pre_compute::RopeCache pass;

    EXPECT_THROW(pass.run_on_model(model), ov::AssertFailure);
}

TEST(PreComputeTest, RopeCacheThrowsOnNonScalarPowerInLongRopeV5) {
    auto model = make_longrope_v5_model({1.0f, 2.0f}, {4.0f, 5.0f}, {1.0f, 2.0f}, {1.0f, 2.0f});
    ov::npuw::patterns::pre_compute::RopeCache pass;

    EXPECT_THROW(pass.run_on_model(model), ov::AssertFailure);
}

// Verifies that the merged RopePatternLLama2 correctly detects and removes the
// LLama2-style sin/cos subgraph (with Concat_2 present, duplicate_freqs=true).
TEST_F(RopeCacheTest, RopeCacheTransformsLLama2Pattern) {
    model = make_rope_model(/*with_concat2=*/true);
    expect_cache({{0.5f, 0.1f}});
}

// Verifies that the merged RopePatternLLama2 correctly detects and removes the
// GPT-style sin/cos subgraph (Concat_2 absent, duplicate_freqs=false).
TEST_F(RopeCacheTest, RopeCacheTransformsGPTPattern) {
    model = make_rope_model(/*with_concat2=*/false);
    expect_cache({{0.5f, 0.1f}}, false);
}

// A model can contain more than one independent RoPE block (e.g. Gemma 4's hybrid attention)
// and every block must be cached, not just the first.
TEST_F(RopeCacheTest, RopeCacheTransformsTwoIndependentRopeBlocks) {
    model = make_multi_rope_model({{0.5f, 0.1f}, {0.2f, 0.05f}});
    expect_cache({{0.2f, 0.05f}, {0.5f, 0.1f}}, true, {}, {{2, 3}, {0, 1}});
}

// Match pairing must key off the shared input node, not vector index - MultiMatcher doesn't
// guarantee a block's Sin and Cos land at the same index. Results are ordered here so naive
// index-based pairing would cross-wire the two blocks' caches.
TEST_F(RopeCacheTest, RopeCacheTransformsTwoIndependentRopeBlocksWithScrambledMatchOrder) {
    model = make_multi_rope_model({{0.5f, 0.1f}, {0.2f, 0.05f}},
                                  /*result_order=*/{{0, false}, {1, false}, {1, true}, {0, true}});
    expect_cache({{0.2f, 0.05f}, {0.5f, 0.1f}}, true, {}, {{1, 2}, {0, 3}});
}

// A pattern match without its sin/cos counterpart (e.g. an unrelated Cos-only computation that
// coincidentally matches the same antecedent chain) must be left in place, not rejected.
TEST_F(RopeCacheTest, RopeCacheLeavesUnpairedCosUntouched) {
    model = make_rope_model_with_lone_cos({0.5f, 0.1f}, {0.2f, 0.05f});
    expect_cache({{0.5f, 0.1f}});
}

TEST_F(RopeCacheTest, RopeCacheLeavesLoneSinUntouched) {
    model = make_multi_rope_model({{0.5f, 0.1f}}, {{0, false}});
    model_ref = model->clone();
}

TEST_F(RopeCacheTest, RopeCacheLeavesLoneCosUntouched) {
    model = make_multi_rope_model({{0.5f, 0.1f}}, {{0, true}});
    model_ref = model->clone();
}

TEST_F(RopeCacheTest, RopeCacheLeavesNonDuplicatingConcatWithLoneCosUntouched) {
    model = make_rope_model_with_lone_cos({0.5f, 0.1f}, {0.2f, 0.05f});
    auto concat = ov::as_type_ptr<ov::op::v0::Concat>(
        model->get_results()[0]->input_value(0).get_node()->input_value(0).get_node_shared_ptr());
    ASSERT_TRUE(concat);
    auto zeros = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 4, 2}, std::vector<float>(8, 0.f));
    concat->input(1).replace_source_output(zeros);
    ASSERT_NO_THROW(model->validate_nodes_and_infer_types());
    model_ref = model->clone();
}

// Qwen3-style export: inv_freq is already a pre-broadcast Constant, no live Broadcast
// node and no ShapeOf->Gather->Concat chain feeding it. The matcher must still fire via
// the optional Broadcast's fallback to matching inv_freq's output directly.
TEST_F(RopeCacheTest, RopeCacheTransformsLLama2PatternWithoutBroadcastChain) {
    model = make_rope_model_no_broadcast(/*with_concat2=*/true);
    expect_cache({{0.5f, 0.1f}});
}

TEST_F(RopeCacheTest, RopeCacheTransformsGPTPatternWithoutBroadcastChain) {
    model = make_rope_model_no_broadcast(/*with_concat2=*/false);
    expect_cache({{0.5f, 0.1f}}, false);
}

// When the Broadcast is bypassed, inv_freq must still have only the supported singleton
// batch dim - anything else (e.g. a real batch dim) would be silently flattened into the
// frequency axis, corrupting the row shape. The matcher must leave
// Sin/Cos untouched rather than misfire on such a constant.
TEST_F(RopeCacheTest, RopeCacheLeavesNonSingletonBatchInvFreqUntouched) {
    model = make_rope_model_no_broadcast_extra_batch_dim();
    model_ref = model->clone();
}

// A Concat following Transpose whose 2nd input isn't the same tensor (e.g. zero-padding for
// partial-rotary models) must not be mistaken for freq duplication - the LUT's second half
// would otherwise be wrong. The matcher must leave Sin/Cos untouched rather than misfire.
TEST_F(RopeCacheTest, RopeCacheLeavesNonDuplicatingConcatUntouched) {
    model = make_rope_model_non_duplicating_concat();
}

class RopeCachePrecisionTest : public RopeCacheTest, public testing::WithParamInterface<ov::element::Type> {
protected:
    void TearDown() override {
        RopeCacheTest::TearDown();
        for (const bool is_cos : {true, false}) {
            const std::string input_name = is_cos ? "npuw_rope_cos_0" : "npuw_rope_sin_0";
            const std::string original_name = is_cos ? "original_cos" : "original_sin";
            EXPECT_EQ(model->input(input_name).get_node()->get_friendly_name(),
                      GetParam() == ov::element::f16 ? original_name : input_name);
        }
    }
};

TEST_P(RopeCachePrecisionTest, PreservesSinCosFriendlyNames) {
    model = make_rope_model_no_broadcast(true, GetParam());
    model->get_results()[0]->input_value(0).get_node()->set_friendly_name("original_sin");
    model->get_results()[1]->input_value(0).get_node()->set_friendly_name("original_cos");
    const float second_frequency = GetParam() == ov::element::f16 ? static_cast<float>(ov::float16(0.1f)) : 0.1f;
    expect_cache({{0.5f, second_frequency}});
    comparator.enable(FunctionsComparator::NAMES);
}

INSTANTIATE_TEST_SUITE_P(RopeCache,
                         RopeCachePrecisionTest,
                         testing::Values(ov::element::f16, ov::element::f32),
                         [](const testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

}  // namespace
