// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/scatter_update.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/tensor.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"

using namespace ov;
using ov::op::internal::MultiHeadLatentAttention;

namespace {

struct MlaCase {
    std::string name;
    size_t batch;
    size_t seq;
    size_t past_len;  // 0: no past input
    std::vector<int32_t> seqlens_k;
    int32_t total;
    size_t num_heads = 3;
    size_t head_size = 12;
    size_t v_head_size = 8;
    size_t v_offset = 3;
    bool constant_total = false;
};

size_t count_type(const std::shared_ptr<Model>& model, const DiscreteTypeInfo& type) {
    const auto ops = model->get_ops();
    return std::count_if(ops.begin(), ops.end(), [&](const std::shared_ptr<Node>& op) {
        return op->get_type_info() == type;
    });
}

// float64 reference of ORT's MultiHeadLatentAttention CPU kernel (rows past total_rows are never read).
void reference(const MlaCase& c,
               const std::vector<float>& q,
               const std::vector<float>& k,
               const std::vector<float>& past,
               std::vector<float>& out,
               std::vector<float>& present,
               size_t present_len) {
    const size_t N = c.num_heads, D = c.head_size, DV = c.v_head_size;
    present.assign(c.batch * present_len * D, 0.0f);
    out.assign(c.batch * c.seq * N * DV, 0.0f);
    for (size_t b = 0; b < c.batch; ++b) {
        const int64_t total_rows = c.seqlens_k[b] + 1;
        const int64_t past_rows = (static_cast<int64_t>(c.seq) == c.total) ? 0 : total_rows - c.seq;
        for (int64_t r = 0; r < std::min<int64_t>(past_rows, c.past_len); ++r)
            std::copy_n(&past[(b * c.past_len + r) * D], D, &present[(b * present_len + r) * D]);
        for (size_t s = 0; s < c.seq; ++s)
            std::copy_n(&k[(b * c.seq + s) * D], D, &present[(b * present_len + past_rows + s) * D]);
        for (size_t s = 0; s < c.seq; ++s) {
            const int64_t limit = std::min<int64_t>(past_rows + s + 1, total_rows);
            for (size_t h = 0; h < N; ++h) {
                const float* qr = &q[((b * c.seq + s) * N + h) * D];
                std::vector<double> scores(limit);
                double mx = -1e300;
                for (int64_t j = 0; j < limit; ++j) {
                    double acc = 0;
                    for (size_t d = 0; d < D; ++d)
                        acc += double(qr[d]) * present[(b * present_len + j) * D + d];
                    scores[j] = acc * 0.25;
                    mx = std::max(mx, scores[j]);
                }
                double sum = 0;
                for (auto& sc : scores)
                    sum += (sc = std::exp(sc - mx));
                for (size_t d = 0; d < DV; ++d) {
                    double acc = 0;
                    for (int64_t j = 0; j < limit; ++j)
                        acc += scores[j] * present[(b * present_len + j) * D + c.v_offset + d];
                    out[((b * c.seq + s) * N + h) * DV + d] = static_cast<float>(acc / sum);
                }
            }
        }
    }
}

class MlaDecompositionTest : public ::testing::TestWithParam<MlaCase> {};

TEST_P(MlaDecompositionTest, MatchesReference) {
    const auto& c = GetParam();
    const size_t N = c.num_heads, D = c.head_size;
    const auto f32 = element::f32;

    auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{int64_t(c.batch), -1, int64_t(N * D)});
    auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{int64_t(c.batch), -1, int64_t(D)});
    auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{-1});
    ParameterVector params{q, k};
    Output<Node> past = op::v0::Constant::create(f32, Shape{0}, {});
    if (c.past_len) {
        auto p = std::make_shared<op::v0::Parameter>(f32, Shape{c.batch, 1, c.past_len, D});
        params.push_back(p);
        past = p;
    }
    params.push_back(seqlens);
    Output<Node> total;
    if (c.constant_total) {
        total = op::v0::Constant::create(element::i32, Shape{1}, {c.total});
    } else {
        auto t = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
        params.push_back(t);
        total = t;
    }
    const auto mla = std::make_shared<MultiHeadLatentAttention>(
        OutputVector{q, k, past, seqlens, total},
        MultiHeadLatentAttention::Config{int64_t(N), int64_t(c.v_head_size), int64_t(c.v_offset), 0.25f});
    mla->set_friendly_name("mla_under_test");
    auto model = std::make_shared<Model>(OutputVector{mla->output(0), mla->output(1)}, params);

    pass::Manager manager;
    manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
    manager.run_passes(model);
    ASSERT_EQ(count_type(model, MultiHeadLatentAttention::get_type_info_static()), 0u);
    EXPECT_EQ(model->get_results()[0]->input_value(0).get_node()->get_friendly_name(), "mla_under_test");
    ASSERT_EQ(count_type(model, op::v13::ScaledDotProductAttention::get_type_info_static()), 1u);
    if (c.past_len) {
        EXPECT_EQ(count_type(model, op::v3::ScatterUpdate::get_type_info_static()), c.batch == 1 ? 1u : 0u);
        EXPECT_EQ(count_type(model, op::v3::ScatterNDUpdate::get_type_info_static()), c.batch == 1 ? 0u : 1u);
    }
    if (c.constant_total && c.total <= static_cast<int32_t>(c.past_len)) {
        EXPECT_EQ(count_type(model, op::v3::Broadcast::get_type_info_static()), 0u)
            << "preallocated cache must not be padded";
    }

    pass::Manager sdpa_manager;
    sdpa_manager.register_pass<pass::ScaledDotProductAttentionDecomposition>();
    sdpa_manager.run_passes(model);

    std::mt19937 gen(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    const auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (auto& x : v)
            x = dist(gen);
        return v;
    };
    auto q_data = random(c.batch * c.seq * N * D);
    auto k_data = random(c.batch * c.seq * D);
    // Padded keys of a right-padded first prompt are never attended: a NaN there must not reach the output.
    if (static_cast<int64_t>(c.seq) == c.total) {
        for (size_t b = 0; b < c.batch; ++b)
            for (size_t r = c.seqlens_k[b] + 1; r < c.seq; ++r)
                std::fill_n(&k_data[(b * c.seq + r) * D], D, std::numeric_limits<float>::quiet_NaN());
    }
    auto past_data = random(c.batch * c.past_len * D);
    // Capacity rows no step ever writes are unspecified: poison them, a read of one must not reach the output.
    for (size_t b = 0; b < c.batch; ++b) {
        const int64_t total_rows = c.seqlens_k[b] + 1;
        const int64_t written_end = (static_cast<int64_t>(c.seq) == c.total ? 0 : total_rows - c.seq) + c.seq;
        for (int64_t r = written_end; r < static_cast<int64_t>(c.past_len); ++r)
            std::fill_n(&past_data[(b * c.past_len + r) * D], D, std::numeric_limits<float>::quiet_NaN());
    }
    auto seqlens_data = c.seqlens_k;
    std::vector<int32_t> total_data{c.total};

    TensorVector inputs{Tensor(f32, Shape{c.batch, c.seq, N * D}, q_data.data()),
                        Tensor(f32, Shape{c.batch, c.seq, D}, k_data.data())};
    if (c.past_len)
        inputs.emplace_back(f32, Shape{c.batch, 1, c.past_len, D}, past_data.data());
    inputs.emplace_back(element::i32, Shape{c.batch}, seqlens_data.data());
    if (!c.constant_total)
        inputs.emplace_back(element::i32, Shape{1}, total_data.data());
    TensorVector outputs(2);
    ASSERT_TRUE(model->evaluate(outputs, inputs));

    const size_t present_len = c.past_len ? std::max<size_t>(c.total, c.past_len) : c.seq;
    ASSERT_EQ(outputs[1].get_shape(), (Shape{c.batch, 1, present_len, D}));
    std::vector<float> ref_out, ref_present;
    reference(c, q_data, k_data, past_data, ref_out, ref_present, present_len);

    const auto* out = outputs[0].data<float>();
    const auto* present = outputs[1].data<float>();
    for (size_t b = 0; b < c.batch; ++b) {
        const size_t total_rows = c.seqlens_k[b] + 1;
        // Rows of a right-padded first prompt beyond total_rows are unspecified (ORT).
        const size_t valid_queries = static_cast<int64_t>(c.seq) == c.total ? std::min(c.seq, total_rows) : c.seq;
        for (size_t i = 0; i < valid_queries * N * c.v_head_size; ++i) {
            const size_t idx = b * c.seq * N * c.v_head_size + i;
            ASSERT_NEAR(out[idx], ref_out[idx], 1e-5f) << "output batch " << b << " element " << i;
        }
        for (size_t i = 0; i < total_rows * D; ++i) {
            const size_t idx = b * present_len * D + i;
            ASSERT_EQ(present[idx], ref_present[idx]) << "present batch " << b << " element " << i;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    MultiHeadLatentAttention,
    MlaDecompositionTest,
    ::testing::Values(MlaCase{"first_prompt_no_past", 1, 5, 0, {4}, 5},
                      MlaCase{"first_prompt_right_padded_single", 1, 5, 0, {1}, 5},
                      MlaCase{"first_prompt_right_padded_single_past", 1, 5, 8, {1}, 5},
                      MlaCase{"first_prompt_right_padded", 2, 5, 0, {4, 2}, 5},
                      MlaCase{"first_prompt_preallocated", 2, 4, 16, {3, 1}, 4},
                      MlaCase{"decode_preallocated", 1, 1, 16, {9}, 10},
                      MlaCase{"decode_preallocated_const_total", 1, 1, 16, {9}, 10, 3, 12, 8, 3, true},
                      MlaCase{"decode_ragged_batch", 3, 1, 16, {9, 3, 15}, 16},
                      MlaCase{"decode_growing", 2, 1, 7, {7, 4}, 8},
                      MlaCase{"chunk_growing", 1, 3, 6, {8}, 9},
                      MlaCase{"chunk_preallocated", 1, 3, 16, {8}, 9},
                      MlaCase{"whole_row_value", 1, 2, 8, {5}, 6, 2, 10, 10, 0},
                      MlaCase{"odd_sizes", 1, 3, 9, {7}, 8, 3, 37, 21, 11}),
    [](const ::testing::TestParamInfo<MlaCase>& info) {
        return info.param.name;
    });

// A masked key must be excluded outright: with a finite f16 fill, a large logit on a future key outweighs a masked
// key's -65504 and the query would attend to the future.
TEST(MlaDecompositionF16, MaskedKeyIsExcludedWithLargeLogits) {
    const auto f16 = element::f16;
    auto q = std::make_shared<op::v0::Parameter>(f16, Shape{1, 2, 1});
    auto k = std::make_shared<op::v0::Parameter>(f16, Shape{1, 2, 1});
    auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, Shape{1});
    auto total = op::v0::Constant::create(element::i32, Shape{1}, {2});
    const auto mla = std::make_shared<MultiHeadLatentAttention>(
        OutputVector{q, k, op::v0::Constant::create(f16, Shape{0}, {}), seqlens, total},
        MultiHeadLatentAttention::Config{1, 1, 0, 1.0f});
    auto model = std::make_shared<Model>(OutputVector{mla->output(0)}, ParameterVector{q, k, seqlens});
    pass::Manager manager;
    manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
    manager.register_pass<pass::ScaledDotProductAttentionDecomposition>();
    manager.run_passes(model);

    std::vector<ov::float16> q_data{ov::float16(200.f), ov::float16(200.f)};
    std::vector<ov::float16> k_data{ov::float16(-200.f), ov::float16(200.f)};
    std::vector<int32_t> seqlens_data{1};
    TensorVector inputs{Tensor(f16, Shape{1, 2, 1}, q_data.data()),
                        Tensor(f16, Shape{1, 2, 1}, k_data.data()),
                        Tensor(element::i32, Shape{1}, seqlens_data.data())};
    TensorVector outputs(1);
    ASSERT_TRUE(model->evaluate(outputs, inputs));
    EXPECT_EQ(static_cast<float>(outputs[0].data<ov::float16>()[0]), -200.f);
    EXPECT_EQ(static_cast<float>(outputs[0].data<ov::float16>()[1]), 200.f);
}

// Structural coverage of both cache writers (ScatterUpdate for batch 1, ScatterNDUpdate for batch > 1): the pass
// output must match a reference decomposition and carry the MLA node's runtime info on every node it creates.
class MlaDecompositionStructure : public TransformationTestsF, public ::testing::WithParamInterface<int64_t> {
protected:
    static std::pair<ParameterVector, OutputVector> build(int64_t batch, std::shared_ptr<Node>& mla_out) {
        const auto f32 = element::f32;
        auto q = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, -1, 24});
        auto k = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, -1, 8});
        auto past = std::make_shared<op::v0::Parameter>(f32, PartialShape{batch, 1, 16, 8});
        auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{batch});
        auto total = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});
        mla_out = std::make_shared<MultiHeadLatentAttention>(OutputVector{q, k, past, seqlens, total},
                                                             MultiHeadLatentAttention::Config{3, 4, 2, 0.25f});
        mla_out->set_friendly_name("mla");
        return {{q, k, past, seqlens, total}, {mla_out->output(0), mla_out->output(1)}};
    }
};

TEST_P(MlaDecompositionStructure, DecomposesWithRuntimeInfo) {
    const auto batch = GetParam();
    manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
    comparator.enable(FunctionsComparator::CmpValues::RUNTIME_KEYS);
    {
        std::shared_ptr<Node> mla;
        auto [params, outputs] = build(batch, mla);
        mla->get_rt_info()["mla_marker"] = std::string("kept");
        model = std::make_shared<Model>(outputs, params);
    }
    {
        std::shared_ptr<Node> mla;
        auto [params, outputs] = build(batch, mla);
        struct ReferencePass : pass::MultiHeadLatentAttentionDecomposition {
            using pass::MultiHeadLatentAttentionDecomposition::decompose;
        } reference_pass;
        const auto decomposed = reference_pass.decompose(ov::as_type_ptr<MultiHeadLatentAttention>(mla));
        decomposed[0].get_node_shared_ptr()->set_friendly_name("mla");
        decomposed[1].get_node_shared_ptr()->set_friendly_name("mla.1");
        model_ref = std::make_shared<Model>(decomposed, params);
        for (const auto& op : model_ref->get_ops()) {
            if (!ov::is_type<op::v0::Parameter>(op) && !ov::is_type<op::v0::Result>(op))
                op->get_rt_info()["mla_marker"] = std::string("kept");
        }
    }
}

INSTANTIATE_TEST_SUITE_P(MultiHeadLatentAttention, MlaDecompositionStructure, ::testing::Values(1, 2));

}  // namespace
