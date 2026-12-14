// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/group_query_attention.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/runtime/properties.hpp"

namespace {

std::shared_ptr<ov::Model> make_marked_sdpa_model(int64_t num_heads, int64_t kv_heads, int64_t head_dim) {
    const auto q =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, num_heads, -1, head_dim});
    const auto k =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kv_heads, -1, head_dim});
    const auto v =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, kv_heads, -1, head_dim});
    const auto mask = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 1, -1, -1});
    const auto valid_rows = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1, 1, 1});

    const auto k_shape = std::make_shared<ov::op::v3::ShapeOf>(k, ov::element::i64);
    const auto kv_len =
        std::make_shared<ov::op::v8::Gather>(k_shape,
                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}),
                                             ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
    const auto end = std::make_shared<ov::op::v15::Squeeze>(kv_len);
    const auto rows =
        std::make_shared<ov::op::v4::Range>(ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {0}),
                                            end,
                                            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1}),
                                            ov::element::i64);
    const auto lhs = std::make_shared<ov::op::v1::Reshape>(
        rows,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 1, -1, 1}),
        false);
    const auto rhs = std::make_shared<ov::op::v1::Reshape>(
        valid_rows,
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {-1, 1, 1, 1}),
        false);
    auto pred = std::make_shared<ov::op::v1::Less>(lhs, rhs);
    pred->get_rt_info()["gqa_valid_kv_rows"] = true;

    const auto zero = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {0.0F});
    const auto guarded_k = std::make_shared<ov::op::v1::Select>(pred, k, zero);
    const auto guarded_v = std::make_shared<ov::op::v1::Select>(pred, v, zero);
    const auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, guarded_k, guarded_v, mask, false);
    return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, v, mask, valid_rows});
}

std::vector<float> ref_single_token_sdpa_f64(const std::vector<float>& q,
                                             const std::vector<float>& k,
                                             const std::vector<float>& v,
                                             const std::vector<float>& mask,
                                             const std::vector<int64_t>& valid_rows,
                                             size_t B,
                                             size_t H,
                                             size_t Hk,
                                             size_t L,
                                             size_t D) {
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const size_t group = H / Hk;
    std::vector<float> out(B * H * D, 0.0F);
    for (size_t b = 0; b < B; ++b) {
        const size_t valid = valid_rows[b] <= 0 ? 0 : std::min(static_cast<size_t>(valid_rows[b]), L);
        for (size_t h = 0; h < H; ++h) {
            const size_t hk = h / group;
            std::vector<double> scores(L, 0.0);
            double max_score = -std::numeric_limits<double>::infinity();
            for (size_t l = 0; l < L; ++l) {
                double dot = 0.0;
                if (l < valid) {
                    const float* q_ptr = q.data() + (b * H + h) * D;
                    const float* k_ptr = k.data() + ((b * Hk + hk) * L + l) * D;
                    for (size_t d = 0; d < D; ++d) {
                        dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_ptr[d]);
                    }
                }
                scores[l] = dot * scale + static_cast<double>(mask[b * L + l]);
                max_score = std::max(max_score, scores[l]);
            }
            double sum = 0.0;
            for (size_t l = 0; l < L; ++l) {
                scores[l] = std::exp(scores[l] - max_score);
                sum += scores[l];
            }
            for (size_t d = 0; d < D; ++d) {
                double acc = 0.0;
                for (size_t l = 0; l < valid; ++l) {
                    const float* v_ptr = v.data() + ((b * Hk + hk) * L + l) * D;
                    acc += (scores[l] / sum) * static_cast<double>(v_ptr[d]);
                }
                out[(b * H + h) * D + d] = static_cast<float>(acc);
            }
        }
    }
    return out;
}

void verify_decode_ignores_stateful_kv_codec(int64_t head_dim, const ov::AnyMap& compile_props) {
    constexpr size_t B = 2;
    constexpr size_t H = 4;
    constexpr size_t Hk = 1;
    constexpr size_t L = 4;
    const size_t D = static_cast<size_t>(head_dim);

    auto model = make_marked_sdpa_model(static_cast<int64_t>(H), static_cast<int64_t>(Hk), head_dim);
    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", compile_props);

    std::stringstream blob;
    compiled.export_model(blob);
    auto imported = core.import_model(blob, "CPU", compile_props);

    auto verify_runtime_model = [](const ov::CompiledModel& cm) {
        bool found_scaled_attn = false;
        for (const auto& op : cm.get_runtime_model()->get_ops()) {
            const auto& rt = op->get_rt_info();
            const auto type_it = rt.find(ov::exec_model_info::LAYER_TYPE);
            if (type_it != rt.end()) {
                const auto layer_type = type_it->second.as<std::string>();
                if (layer_type == "ScaledAttn" || layer_type == "ScaledDotProductAttention") {
                    found_scaled_attn = true;
                    const auto kv_it = rt.find("kv_cache_precision");
                    ASSERT_NE(kv_it, rt.end());
                    EXPECT_EQ(kv_it->second.as<std::string>(), "f32");
                }
            }
        }
        EXPECT_TRUE(found_scaled_attn);
    };
    verify_runtime_model(compiled);
    verify_runtime_model(imported);

    std::vector<float> q_data(B * H * D);
    std::vector<float> k_data(B * Hk * L * D);
    std::vector<float> v_data(B * Hk * L * D);
    for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = 0.05F * static_cast<float>(static_cast<int>(i % 13) - 6);
    }
    for (size_t i = 0; i < k_data.size(); ++i) {
        k_data[i] = 0.04F * static_cast<float>(static_cast<int>(i % 11) - 5);
        // Distinct nonzero V rows so raw-vs-codec misinterpretation fails loudly.
        v_data[i] = 0.25F + 0.07F * static_cast<float>(static_cast<int>(i % 17) - 8);
    }

    auto run_case = [&](ov::CompiledModel& cm, const std::vector<int64_t>& valid_rows, bool poison_tail) {
        auto k_in = k_data;
        auto v_in = v_data;
        std::vector<float> mask_data(B * L, 0.0F);
        for (size_t b = 0; b < B; ++b) {
            for (size_t l = static_cast<size_t>(valid_rows[b]); l < L; ++l) {
                mask_data[b * L + l] = std::numeric_limits<float>::lowest();
                if (poison_tail) {
                    const size_t base = (b * Hk * L + l) * D;
                    std::fill_n(k_in.data() + base, D, std::numeric_limits<float>::quiet_NaN());
                    std::fill_n(v_in.data() + base, D, std::numeric_limits<float>::quiet_NaN());
                }
            }
        }
        const auto k_before = k_in;
        const auto v_before = v_in;

        auto req = cm.create_infer_request();
        req.set_input_tensor(0, ov::Tensor(ov::element::f32, {B, H, 1, D}, q_data.data()));
        req.set_input_tensor(1, ov::Tensor(ov::element::f32, {B, Hk, L, D}, k_in.data()));
        req.set_input_tensor(2, ov::Tensor(ov::element::f32, {B, Hk, L, D}, v_in.data()));
        req.set_input_tensor(3, ov::Tensor(ov::element::f32, {B, 1, 1, L}, mask_data.data()));
        req.set_input_tensor(4, ov::Tensor(ov::element::i64, {B, 1, 1}, const_cast<int64_t*>(valid_rows.data())));
        req.infer();

        // Raw K/V inputs must remain bit-identical (never mutated in place).
        ASSERT_EQ(std::memcmp(k_in.data(), k_before.data(), k_in.size() * sizeof(float)), 0);
        ASSERT_EQ(std::memcmp(v_in.data(), v_before.data(), v_in.size() * sizeof(float)), 0);

        const auto expected = ref_single_token_sdpa_f64(q_data, k_in, v_in, mask_data, valid_rows, B, H, Hk, L, D);
        const auto out = req.get_output_tensor(0);
        ASSERT_EQ(out.get_size(), expected.size());
        const auto* actual = out.data<const float>();
        for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_TRUE(std::isfinite(actual[i])) << "non-finite output at index " << i;
            EXPECT_NEAR(actual[i], expected[i], 1e-4F) << "mismatch at index " << i;
        }
    };

    for (auto* cm : {&compiled, &imported}) {
        // Unpadded decode (zero scratch path) and ragged padded decode with NaN tails.
        run_case(*cm, {4, 4}, false);
        run_case(*cm, {4, 2}, true);
    }
}

}  // namespace

TEST(SDPAValidKVLengthsCPUTest, smoke_DecodeHead32GroupSize64IgnoresStatefulKVCacheOptions) {
    const ov::AnyMap props = {
        {ov::hint::inference_precision.name(), ov::element::f32},
        {ov::hint::kv_cache_precision.name(), ov::element::u4},
        {ov::key_cache_group_size.name(), static_cast<uint64_t>(64)},
        {ov::value_cache_group_size.name(), static_cast<uint64_t>(64)},
    };
    verify_decode_ignores_stateful_kv_codec(32, props);
}

TEST(SDPAValidKVLengthsCPUTest, smoke_DecodeHead64TurboIgnoresStatefulKVCacheCodec) {
    const ov::AnyMap props = {
        {ov::hint::inference_precision.name(), ov::element::f32},
        {ov::key_cache_precision.name(), ov::element::u4},
        {ov::value_cache_precision.name(), ov::element::u4},
        {ov::internal::key_cache_quant_alg.name(), ov::internal::CacheQuantAlgorithm::TURBO},
        {ov::internal::value_cache_quant_alg.name(), ov::internal::CacheQuantAlgorithm::TURBO},
    };
    verify_decode_ignores_stateful_kv_codec(64, props);
}

TEST(SDPAValidKVLengthsCPUTest, smoke_GroupQueryAttentionDynamicBatchPreallocatedQuerySeqlensFuses) {
    constexpr size_t B = 2;
    constexpr int64_t H = 4;
    constexpr int64_t Hk = 2;
    constexpr size_t S = 2;
    constexpr int64_t cap = 8;
    constexpr int64_t D = 16;

    const auto q = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, H, -1, D});
    const auto k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, Hk, -1, D});
    const auto v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, Hk, -1, D});
    const auto past_k = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, Hk, cap, D});
    const auto past_v = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, Hk, cap, D});
    const auto seqlens_k = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    const auto total_seq_len = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{});
    const auto query_seqlens = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});

    ov::OutputVector args = {q, k, v, past_k, past_v, seqlens_k, total_seq_len};
    while (args.size() < static_cast<size_t>(ov::op::internal::GroupQueryAttentionInputs::QUERY_SEQLENS)) {
        args.push_back(ov::op::v0::Constant::create(ov::element::f32, ov::Shape{0}, {}));
    }
    args.push_back(query_seqlens);

    const auto gqa = std::make_shared<ov::op::internal::GroupQueryAttention>(args, H, Hk, 0.0F, false, false);
    auto model = std::make_shared<ov::Model>(
        ov::ResultVector{std::make_shared<ov::op::v0::Result>(gqa->output(0)),
                         std::make_shared<ov::op::v0::Result>(gqa->output(1)),
                         std::make_shared<ov::op::v0::Result>(gqa->output(2))},
        ov::ParameterVector{q, k, v, past_k, past_v, seqlens_k, total_seq_len, query_seqlens});

    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", {{ov::hint::inference_precision.name(), ov::element::f32}});

    bool found_scaled_attn = false;
    for (const auto& op : compiled.get_runtime_model()->get_ops()) {
        const auto& rt = op->get_rt_info();
        const auto type_it = rt.find(ov::exec_model_info::LAYER_TYPE);
        if (type_it != rt.end()) {
            const auto layer_type = type_it->second.as<std::string>();
            if (layer_type == "ScaledAttn" || layer_type == "ScaledDotProductAttention") {
                found_scaled_attn = true;
            }
        }
    }
    ASSERT_TRUE(found_scaled_attn) << "GroupQueryAttention must fuse into native CPU ScaledDotProductAttention";

    // Batch 0: past=2, query_seqlens=2 -> total=4 (valid rows 0..3).
    // Batch 1: past=1, query_seqlens=1 -> total=2 (valid rows 0..1; row 1 of Q/K/V is right-padded).
    // Rows [valid..cap) in past_k/past_v are NaN-poisoned to ensure tail rows never leak into output.
    const std::vector<size_t> past_lens = {2, 1};
    const std::vector<int32_t> q_lens = {2, 1};
    const std::vector<int32_t> seqlens_k_data = {3, 1};  // total - 1
    int32_t total_len_val = 4;

    std::vector<float> q_data(B * H * S * D);
    std::vector<float> k_data(B * Hk * S * D);
    std::vector<float> v_data(B * Hk * S * D);
    for (size_t i = 0; i < q_data.size(); ++i) {
        q_data[i] = 0.06F * static_cast<float>(static_cast<int>(i % 13) - 6);
    }
    for (size_t i = 0; i < k_data.size(); ++i) {
        k_data[i] = 0.05F * static_cast<float>(static_cast<int>(i % 11) - 5);
        v_data[i] = 0.2F + 0.04F * static_cast<float>(static_cast<int>(i % 17) - 8);
    }

    std::vector<float> past_k_data(B * Hk * cap * D, std::numeric_limits<float>::quiet_NaN());
    std::vector<float> past_v_data(B * Hk * cap * D, std::numeric_limits<float>::quiet_NaN());
    for (size_t b = 0; b < B; ++b) {
        for (size_t hk = 0; hk < static_cast<size_t>(Hk); ++hk) {
            for (size_t l = 0; l < past_lens[b]; ++l) {
                for (size_t d = 0; d < static_cast<size_t>(D); ++d) {
                    const size_t idx = ((b * Hk + hk) * cap + l) * D + d;
                    past_k_data[idx] = 0.03F * static_cast<float>(static_cast<int>((idx + 3) % 9) - 4);
                    past_v_data[idx] = 0.15F + 0.05F * static_cast<float>(static_cast<int>((idx + 5) % 11) - 5);
                }
            }
        }
    }

    // Build expected full KV cache per batch (past + valid current rows) and compute causal f64 reference.
    const double scale = 1.0 / std::sqrt(static_cast<double>(D));
    const size_t group = static_cast<size_t>(H / Hk);
    std::vector<float> expected(B * H * S * D, 0.0F);
    for (size_t b = 0; b < B; ++b) {
        const size_t valid_total = past_lens[b] + static_cast<size_t>(q_lens[b]);
        std::vector<float> kv_k(Hk * valid_total * D);
        std::vector<float> kv_v(Hk * valid_total * D);
        for (size_t hk = 0; hk < static_cast<size_t>(Hk); ++hk) {
            for (size_t l = 0; l < past_lens[b]; ++l) {
                std::copy_n(past_k_data.data() + ((b * Hk + hk) * cap + l) * D,
                            D,
                            kv_k.data() + (hk * valid_total + l) * D);
                std::copy_n(past_v_data.data() + ((b * Hk + hk) * cap + l) * D,
                            D,
                            kv_v.data() + (hk * valid_total + l) * D);
            }
            for (size_t s = 0; s < static_cast<size_t>(q_lens[b]); ++s) {
                std::copy_n(k_data.data() + ((b * Hk + hk) * S + s) * D,
                            D,
                            kv_k.data() + (hk * valid_total + past_lens[b] + s) * D);
                std::copy_n(v_data.data() + ((b * Hk + hk) * S + s) * D,
                            D,
                            kv_v.data() + (hk * valid_total + past_lens[b] + s) * D);
            }
        }
        for (size_t h = 0; h < static_cast<size_t>(H); ++h) {
            const size_t hk = h / group;
            for (size_t s = 0; s < static_cast<size_t>(q_lens[b]); ++s) {
                const size_t causal_end = past_lens[b] + s + 1;
                std::vector<double> scores(causal_end, 0.0);
                double max_score = -std::numeric_limits<double>::infinity();
                for (size_t l = 0; l < causal_end; ++l) {
                    double dot = 0.0;
                    const float* q_ptr = q_data.data() + ((b * H + h) * S + s) * D;
                    const float* k_ptr = kv_k.data() + (hk * valid_total + l) * D;
                    for (size_t d = 0; d < static_cast<size_t>(D); ++d) {
                        dot += static_cast<double>(q_ptr[d]) * static_cast<double>(k_ptr[d]);
                    }
                    scores[l] = dot * scale;
                    max_score = std::max(max_score, scores[l]);
                }
                double sum = 0.0;
                for (size_t l = 0; l < causal_end; ++l) {
                    scores[l] = std::exp(scores[l] - max_score);
                    sum += scores[l];
                }
                for (size_t d = 0; d < static_cast<size_t>(D); ++d) {
                    double acc = 0.0;
                    for (size_t l = 0; l < causal_end; ++l) {
                        acc += (scores[l] / sum) * static_cast<double>(kv_v[(hk * valid_total + l) * D + d]);
                    }
                    expected[((b * S + s) * H + h) * D + d] = static_cast<float>(acc);
                }
            }
        }
    }

    auto req = compiled.create_infer_request();
    req.set_input_tensor(
        0,
        ov::Tensor(ov::element::f32, {B, static_cast<size_t>(H), S, static_cast<size_t>(D)}, q_data.data()));
    req.set_input_tensor(
        1,
        ov::Tensor(ov::element::f32, {B, static_cast<size_t>(Hk), S, static_cast<size_t>(D)}, k_data.data()));
    req.set_input_tensor(
        2,
        ov::Tensor(ov::element::f32, {B, static_cast<size_t>(Hk), S, static_cast<size_t>(D)}, v_data.data()));
    req.set_input_tensor(3,
                         ov::Tensor(ov::element::f32,
                                    {B, static_cast<size_t>(Hk), static_cast<size_t>(cap), static_cast<size_t>(D)},
                                    past_k_data.data()));
    req.set_input_tensor(4,
                         ov::Tensor(ov::element::f32,
                                    {B, static_cast<size_t>(Hk), static_cast<size_t>(cap), static_cast<size_t>(D)},
                                    past_v_data.data()));
    req.set_input_tensor(5, ov::Tensor(ov::element::i32, {B}, const_cast<int32_t*>(seqlens_k_data.data())));
    req.set_input_tensor(6, ov::Tensor(ov::element::i32, {}, &total_len_val));
    req.set_input_tensor(7, ov::Tensor(ov::element::i32, {B}, const_cast<int32_t*>(q_lens.data())));
    req.infer();

    const auto out = req.get_output_tensor(0);
    ASSERT_EQ(out.get_shape(), (ov::Shape{B, S, static_cast<size_t>(H * D)}));
    const auto* actual = out.data<const float>();
    for (size_t b = 0; b < B; ++b) {
        for (size_t h = 0; h < static_cast<size_t>(H); ++h) {
            for (size_t s = 0; s < static_cast<size_t>(q_lens[b]); ++s) {
                for (size_t d = 0; d < static_cast<size_t>(D); ++d) {
                    const size_t idx = ((b * S + s) * H + h) * D + d;
                    ASSERT_TRUE(std::isfinite(actual[idx]))
                        << "non-finite output at b=" << b << " h=" << h << " s=" << s << " d=" << d;
                    EXPECT_NEAR(actual[idx], expected[idx], 1e-4F)
                        << "mismatch at b=" << b << " h=" << h << " s=" << s << " d=" << d;
                }
            }
        }
    }
}
