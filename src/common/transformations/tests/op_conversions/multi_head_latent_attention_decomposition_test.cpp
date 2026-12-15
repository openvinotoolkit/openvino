// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/multi_head_latent_attention_decomposition.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/shape_of.hpp"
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
    float scale = 0.25f;
};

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
                    scores[j] = acc * c.scale;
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

struct MlaBuild {
    ParameterVector params;
    std::shared_ptr<MultiHeadLatentAttention> mla;
};

MlaBuild build_mla(const MlaCase& c, element::Type type) {
    const size_t N = c.num_heads, D = c.head_size;
    auto q = std::make_shared<op::v0::Parameter>(type, PartialShape{int64_t(c.batch), -1, int64_t(N * D)});
    auto k = std::make_shared<op::v0::Parameter>(type, PartialShape{int64_t(c.batch), -1, int64_t(D)});
    auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{-1});
    ParameterVector params{q, k};
    Output<Node> past = op::v0::Constant::create(type, Shape{0}, {});
    if (c.past_len) {
        auto p = std::make_shared<op::v0::Parameter>(type, Shape{c.batch, 1, c.past_len, D});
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
    auto mla = std::make_shared<MultiHeadLatentAttention>(
        OutputVector{q, k, past, seqlens, total},
        MultiHeadLatentAttention::Config{int64_t(N), int64_t(c.v_head_size), int64_t(c.v_offset), c.scale});
    mla->set_friendly_name("mla");
    return {params, mla};
}

std::shared_ptr<Model> getModel(const MlaCase& c, element::Type type) {
    auto built = build_mla(c, type);
    return std::make_shared<Model>(OutputVector{built.mla->output(0), built.mla->output(1)}, built.params);
}

// Reference lowering through the passes' own decompose(); the names follow what the pass gives its outputs.
std::shared_ptr<Model> getModelRef(const MlaCase& c, element::Type type, bool decompose_sdpa) {
    struct ReferencePass : pass::MultiHeadLatentAttentionDecomposition {
        using pass::MultiHeadLatentAttentionDecomposition::decompose;
    };
    auto built = build_mla(c, type);
    auto outputs = ReferencePass().decompose(built.mla);
    outputs[0].get_node_shared_ptr()->set_friendly_name("mla");
    outputs[1].get_node_shared_ptr()->set_friendly_name("mla.1");
    auto ref = std::make_shared<Model>(outputs, built.params);
    if (decompose_sdpa) {
        for (const auto& op : ref->get_ops()) {
            if (const auto sdpa = ov::as_type_ptr<op::v13::ScaledDotProductAttention>(op)) {
                ov::replace_node(sdpa, pass::ScaledDotProductAttentionDecomposition().decompose(sdpa));
                break;
            }
        }
        ref->validate_nodes_and_infer_types();
    }
    return ref;
}

std::vector<MlaCase> mla_cases() {
    return {MlaCase{"first_prompt_no_past", 1, 5, 0, {4}, 5},
            MlaCase{"first_prompt_right_padded_single", 1, 5, 0, {1}, 5},
            MlaCase{"first_prompt_right_padded_single_past", 1, 5, 8, {1}, 5},
            MlaCase{"first_prompt_right_padded", 2, 5, 0, {4, 2}, 5},
            MlaCase{"first_prompt_preallocated", 2, 4, 16, {3, 1}, 4},
            MlaCase{"first_prompt_preallocated_long_index", 1, 1, 8, {5}, 1},
            MlaCase{"decode_preallocated_long_index", 2, 1, 8, {4, 6}, 3},
            MlaCase{"decode_preallocated", 1, 1, 16, {9}, 10},
            MlaCase{"decode_preallocated_const_total", 1, 1, 16, {9}, 10, 3, 12, 8, 3, true},
            MlaCase{"decode_ragged_batch", 3, 1, 16, {9, 3, 15}, 16},
            MlaCase{"decode_growing", 2, 1, 7, {7, 4}, 8},
            MlaCase{"chunk_growing", 1, 3, 6, {8}, 9},
            MlaCase{"chunk_preallocated", 1, 3, 16, {8}, 9},
            MlaCase{"whole_row_value", 1, 2, 8, {5}, 6, 2, 10, 10, 0},
            MlaCase{"odd_sizes", 1, 3, 9, {7}, 8, 3, 37, 21, 11}};
}

std::string case_name(const ::testing::TestParamInfo<MlaCase>& info) {
    return info.param.name;
}

// Both passes run in the fixture; the transformed model is also evaluated against an oracle in TearDown.
class MlaDecompositionTestsF : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
        manager.register_pass<pass::ScaledDotProductAttentionDecomposition>();
    }
    void TearDown() override {
        TransformationTestsF::TearDown();
        if (!HasFailure() && check_values) {
            check_values(model);
        }
    }
    std::function<void(const std::shared_ptr<Model>&)> check_values;
};

void check_against_reference(const MlaCase& c, const std::shared_ptr<Model>& model) {
    const size_t N = c.num_heads, D = c.head_size;
    const auto f32 = element::f32;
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
        for (size_t i = 0; i < c.seq * N * c.v_head_size; ++i) {
            const size_t idx = b * c.seq * N * c.v_head_size + i;
            ASSERT_NEAR(out[idx], ref_out[idx], 1e-5f) << "output batch " << b << " element " << i;
        }
        const auto written_rows = c.seq == static_cast<size_t>(c.total) ? std::min(total_rows, c.seq) : total_rows;
        for (size_t i = 0; i < written_rows * D; ++i) {
            const size_t idx = b * present_len * D + i;
            ASSERT_EQ(present[idx], ref_present[idx]) << "present batch " << b << " element " << i;
        }
    }
}

class MlaDecompositionValues : public MlaDecompositionTestsF, public ::testing::WithParamInterface<MlaCase> {};

TEST_P(MlaDecompositionValues, MatchesOrtReference) {
    const auto c = GetParam();
    model = getModel(c, element::f32);
    model_ref = getModelRef(c, element::f32, true);
    check_values = [c](const std::shared_ptr<Model>& transformed) {
        check_against_reference(c, transformed);
    };
}

INSTANTIATE_TEST_SUITE_P(MultiHeadLatentAttention, MlaDecompositionValues, ::testing::ValuesIn(mla_cases()), case_name);

class MlaDecompositionStructureTestsF : public TransformationTestsF {
protected:
    void TearDown() override {
        TransformationTestsF::TearDown();
        if (!HasFailure() && check_model) {
            check_model(model);
        }
    }
    std::function<void(const std::shared_ptr<Model>&)> check_model;
};

TEST_F(MlaDecompositionStructureTestsF, BatchedAttentionReadsTheValidPrefixNotTheAllocation) {
    MlaCase c{"short_decode", 2, 1, 64, {1, 4}, 64};
    c.constant_total = true;
    const auto build_with_const_lengths = [&]() {
        auto built = build_mla(c, element::f32);
        auto lengths = op::v0::Constant::create(element::i32, Shape{c.batch}, c.seqlens_k);
        built.mla->input(3).replace_source_output(lengths);
        return built;
    };
    {
        auto built = build_with_const_lengths();
        model = std::make_shared<Model>(built.mla->outputs(), built.params);
    }
    {
        struct ReferencePass : pass::MultiHeadLatentAttentionDecomposition {
            using pass::MultiHeadLatentAttentionDecomposition::decompose;
        };
        auto built = build_with_const_lengths();
        auto outputs = ReferencePass().decompose(built.mla);
        outputs[0].get_node_shared_ptr()->set_friendly_name("mla");
        outputs[1].get_node_shared_ptr()->set_friendly_name("mla.1");
        model_ref = std::make_shared<Model>(outputs, built.params);
    }
    manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
    check_model = [](const std::shared_ptr<Model>& transformed) {
        for (const auto& node : transformed->get_ordered_ops()) {
            if (auto sdpa = as_type_ptr<op::v13::ScaledDotProductAttention>(node)) {
                EXPECT_EQ(sdpa->get_input_partial_shape(1)[2], Dimension(5));
                EXPECT_EQ(sdpa->get_input_partial_shape(2)[2], Dimension(5));
                return;
            }
        }
        FAIL() << "Expected an SDPA over the five valid rows";
    };
}

TEST_F(MlaDecompositionStructureTestsF, StaticWholeRowReachesSdpaWithoutSliceOrShapeQueries) {
    struct InspectInputs : pass::MultiHeadLatentAttentionDecomposition {
        bool called = false;
        Output<Node> make_sdpa(const Output<Node>& q,
                               const Output<Node>& k,
                               const Output<Node>& v,
                               const Output<Node>& mask,
                               float scale) override {
            called = true;
            EXPECT_EQ(k, v);
            return MultiHeadLatentAttentionDecomposition::make_sdpa(q, k, v, mask, scale);
        }
    };
    const MlaCase c{"whole_row", 2, 3, 0, {2, 2}, 3, 2, 8, 8, 0};
    const auto build_static = [&]() {
        auto built = build_mla(c, element::f32);
        built.params[0]->set_partial_shape(Shape{c.batch, c.seq, c.num_heads * c.head_size});
        built.params[1]->set_partial_shape(Shape{c.batch, c.seq, c.head_size});
        return built;
    };
    {
        auto built = build_static();
        model = std::make_shared<Model>(built.mla->outputs(), built.params);
        model->validate_nodes_and_infer_types();
    }
    {
        struct ReferencePass : pass::MultiHeadLatentAttentionDecomposition {
            using pass::MultiHeadLatentAttentionDecomposition::decompose;
        };
        auto built = build_static();
        built.params[0]->validate_and_infer_types();
        built.params[1]->validate_and_infer_types();
        built.mla->validate_and_infer_types();
        auto outputs = ReferencePass().decompose(built.mla);
        outputs[0].get_node_shared_ptr()->set_friendly_name("mla");
        outputs[1].get_node_shared_ptr()->set_friendly_name("mla.1");
        model_ref = std::make_shared<Model>(outputs, built.params);
    }
    auto probe = manager.register_pass<InspectInputs>();
    check_model = [probe](const std::shared_ptr<Model>& transformed) {
        EXPECT_TRUE(probe->called);
        for (const auto& op : transformed->get_ordered_ops()) {
            EXPECT_FALSE(is_type<op::v3::ShapeOf>(op)) << op->get_friendly_name();
        }
    };
}

// A masked key must be excluded outright: with a finite f16 fill, a large logit on a future key outweighs a masked
// key's -65504 and the query would attend to the future.
class MlaDecompositionF16 : public MlaDecompositionTestsF {};

TEST_F(MlaDecompositionF16, MaskedKeyIsExcludedWithLargeLogits) {
    const MlaCase c{"f16_large_logits", 1, 2, 0, {1}, 2, 1, 1, 1, 0, true, 1.0f};
    model = getModel(c, element::f16);
    model_ref = getModelRef(c, element::f16, true);
    check_values = [](const std::shared_ptr<Model>& transformed) {
        std::vector<ov::float16> q_data{ov::float16(200.f), ov::float16(200.f)};
        std::vector<ov::float16> k_data{ov::float16(-200.f), ov::float16(200.f)};
        std::vector<int32_t> seqlens_data{1};
        TensorVector inputs{Tensor(element::f16, Shape{1, 2, 1}, q_data.data()),
                            Tensor(element::f16, Shape{1, 2, 1}, k_data.data()),
                            Tensor(element::i32, Shape{1}, seqlens_data.data())};
        TensorVector outputs(2);
        ASSERT_TRUE(transformed->evaluate(outputs, inputs));
        EXPECT_EQ(static_cast<float>(outputs[0].data<ov::float16>()[0]), -200.f);
        EXPECT_EQ(static_cast<float>(outputs[0].data<ov::float16>()[1]), 200.f);
    };
}

// A scale that rounds to the narrow type's maximum, or leaves its range, must still lower to a valid graph.
struct ScaleCase {
    element::Type type;
    float scale;
};

class MlaDecompositionBoundaryScale : public MlaDecompositionTestsF, public ::testing::WithParamInterface<ScaleCase> {};

TEST_P(MlaDecompositionBoundaryScale, Lowers) {
    const auto& p = GetParam();
    const MlaCase c{"scale", 1, 2, 0, {1}, 2, 1, 2, 1, 0, true, p.scale};
    model = getModel(c, p.type);
    model_ref = getModelRef(c, p.type, true);
}

INSTANTIATE_TEST_SUITE_P(MultiHeadLatentAttention,
                         MlaDecompositionBoundaryScale,
                         ::testing::Values(ScaleCase{element::f16, 65505.f},
                                           ScaleCase{element::f16, 65536.f},
                                           ScaleCase{element::bf16, 3.4e38f},
                                           ScaleCase{element::bf16, 1e-39f}));

// The f32 scale attribute must survive an f16 model: 65536 is not an f16 value, yet the scaled logits are finite.
TEST_F(MlaDecompositionF16, ScaleOutsideF16RangeIsPreserved) {
    const MlaCase c{"f16_wide_scale", 1, 2, 0, {1}, 2, 1, 2, 1, 0, true, 65536.0f};
    model = getModel(c, element::f16);
    model_ref = getModelRef(c, element::f16, true);
    check_values = [](const std::shared_ptr<Model>& transformed) {
        const auto h = [](float v) {
            return ov::float16(v);
        };
        std::vector<ov::float16> q_data{h(1 / 256.f), h(0.f), h(1 / 256.f), h(0.f)};
        std::vector<ov::float16> k_data{h(1 / 256.f), h(1.f), h(-1 / 256.f), h(-1.f)};
        std::vector<int32_t> seqlens_data{1};
        TensorVector inputs{Tensor(element::f16, Shape{1, 2, 2}, q_data.data()),
                            Tensor(element::f16, Shape{1, 2, 2}, k_data.data()),
                            Tensor(element::i32, Shape{1}, seqlens_data.data())};
        TensorVector outputs(2);
        ASSERT_TRUE(transformed->evaluate(outputs, inputs));
        // Row 1 attends to both keys with logits {1, -1}.
        EXPECT_NEAR(static_cast<float>(outputs[0].data<ov::float16>()[1]), 0.7616f / 256.f, 1e-4f);
    };
}

// Only the MLA pass runs: every node it creates must carry the MLA node's runtime info, and the outputs its name.
class MlaDecompositionRuntimeInfo : public TransformationTestsF, public ::testing::WithParamInterface<MlaCase> {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
    }
};

TEST_P(MlaDecompositionRuntimeInfo, KeepsRuntimeInfoAndNames) {
    const auto c = GetParam();
    const auto mark = [](const std::shared_ptr<Node>& node) {
        node->get_rt_info()["mla_marker"] = std::string("kept");
    };
    model = getModel(c, element::f32);
    for (const auto& op : model->get_ops()) {
        if (ov::is_type<MultiHeadLatentAttention>(op))
            mark(op);
    }
    model_ref = getModelRef(c, element::f32, false);
    for (const auto& op : model_ref->get_ops()) {
        if (!ov::is_type<op::v0::Parameter>(op) && !ov::is_type<op::v0::Result>(op))
            mark(op);
    }
}

// One case per cache writer: ScatterUpdate (batch 1) and ScatterNDUpdate (batch > 1).
INSTANTIATE_TEST_SUITE_P(MultiHeadLatentAttention,
                         MlaDecompositionRuntimeInfo,
                         ::testing::Values(MlaCase{"single_batch_decode", 1, 1, 16, {9}, 10},
                                           MlaCase{"batched_decode", 2, 1, 7, {7, 4}, 8}),
                         case_name);

}  // namespace
