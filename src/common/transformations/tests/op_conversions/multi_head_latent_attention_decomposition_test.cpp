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
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/equal.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/greater_eq.hpp"
#include "openvino/op/less.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/range.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/scatter_nd_update.hpp"
#include "openvino/op/select.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/reference/multi_head_latent_attention.hpp"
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

void reference(const MlaCase& c,
               const std::vector<float>& q,
               const std::vector<float>& k,
               const std::vector<float>& past,
               std::vector<float>& out,
               std::vector<float>& present,
               size_t present_len) {
    out.assign(c.batch * c.seq * c.num_heads * c.v_head_size, 0.0f);
    present.assign(c.batch * present_len * c.head_size, 0.0f);
    ov::reference::multi_head_latent_attention(
        q.data(),
        k.data(),
        past.data(),
        c.seqlens_k.data(),
        c.total,
        out.data(),
        present.data(),
        {c.batch, c.seq, c.past_len, present_len, c.num_heads, c.head_size, c.v_head_size, c.v_offset, c.scale});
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
            MlaCase{"first_prompt_preallocated_long_index_batched", 2, 2, 8, {5, 1}, 2},
            MlaCase{"first_prompt_preallocated_long_index_const_total", 2, 2, 8, {5, 1}, 2, 3, 12, 8, 3, true},
            MlaCase{"decode_preallocated_long_index_const_total", 2, 1, 8, {4, 6}, 3, 3, 12, 8, 3, true},
            MlaCase{"first_prompt_full_cache_const_total", 2, 4, 4, {3, 1}, 4, 3, 12, 8, 3, true},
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
public:
    MlaDecompositionStructureTestsF() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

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
    {
        auto built = build_mla(c, element::f32);
        auto lengths = op::v0::Constant::create(element::i32, Shape{c.batch}, c.seqlens_k);
        built.mla->input(3).replace_source_output(lengths);
        model = std::make_shared<Model>(built.mla->outputs(), built.params);
    }
    {
        // Build the expected lowered graph independently of MultiHeadLatentAttentionDecomposition::decompose().
        const auto i64_1d = [](const std::vector<int64_t>& vals) {
            return op::v0::Constant::create(element::i64, Shape{vals.size()}, vals);
        };
        const auto i64_0d = [](int64_t val) {
            return op::v0::Constant::create(element::i64, Shape{}, {val});
        };

        auto q = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, -1, 36});
        auto k = std::make_shared<op::v0::Parameter>(element::f32, PartialShape{2, -1, 12});
        auto past = std::make_shared<op::v0::Parameter>(element::f32, Shape{2, 1, 64, 12});
        auto unused_seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{-1});

        auto seq_len = std::make_shared<op::v8::Gather>(std::make_shared<op::v3::ShapeOf>(q), i64_1d({1}), i64_0d(0));
        auto total = i64_1d({64});
        auto total_rows = i64_1d({2, 5});
        auto first_prompt = std::make_shared<op::v1::Equal>(seq_len, total);
        auto past_rows = std::make_shared<op::v1::Select>(first_prompt,
                                                          i64_1d({0}),
                                                          std::make_shared<op::v1::Subtract>(total_rows, seq_len));

        auto key_4d = std::make_shared<op::v0::Unsqueeze>(k, i64_1d({1}));
        auto k_seq_len =
            std::make_shared<op::v8::Gather>(std::make_shared<op::v3::ShapeOf>(key_4d), i64_0d(2), i64_0d(0));
        auto steps = std::make_shared<op::v4::Range>(i64_0d(0), k_seq_len, i64_0d(1), element::i64);
        auto rows = std::make_shared<op::v1::Add>(std::make_shared<op::v0::Unsqueeze>(past_rows, i64_1d({1})), steps);
        auto rows_shape = std::make_shared<op::v3::ShapeOf>(rows);
        auto batch_range = std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(2), i64_0d(1), element::i64);
        auto batch_idx =
            std::make_shared<op::v3::Broadcast>(std::make_shared<op::v0::Unsqueeze>(batch_range, i64_1d({1})),
                                                rows_shape);
        auto head_idx = std::make_shared<op::v3::Broadcast>(i64_0d(0), rows_shape);
        auto indices =
            std::make_shared<op::v0::Concat>(OutputVector{std::make_shared<op::v0::Unsqueeze>(batch_idx, i64_1d({-1})),
                                                          std::make_shared<op::v0::Unsqueeze>(head_idx, i64_1d({-1})),
                                                          std::make_shared<op::v0::Unsqueeze>(rows, i64_1d({-1}))},
                                             -1);
        auto updates = std::make_shared<op::v15::Squeeze>(key_4d, i64_1d({1}));
        auto present = std::make_shared<op::v15::ScatterNDUpdate>(past, indices, updates);
        present->set_friendly_name("mla.1");

        // Constant seqlens_k = {1, 4} folds the valid-prefix endpoint directly to {5} without Concat/ReduceMax.
        auto cache_slice = std::make_shared<op::v8::Slice>(present, i64_1d({0}), i64_1d({5}), i64_1d({1}), i64_1d({2}));
        auto row_pos = std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(5), i64_0d(1), element::i64);
        auto valid_rows =
            std::make_shared<op::v1::Less>(std::make_shared<op::v1::Reshape>(row_pos, i64_1d({1, 1, -1, 1}), false),
                                           std::make_shared<op::v1::Reshape>(total_rows, i64_1d({-1, 1, 1, 1}), false));
        auto cache = std::make_shared<op::v1::Select>(valid_rows,
                                                      cache_slice,
                                                      op::v0::Constant::create(element::f32, Shape{}, {0.0f}));

        auto key_pos = std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(5), i64_0d(1), element::i64);
        auto value = std::make_shared<op::v8::Slice>(cache, i64_1d({3}), i64_1d({11}), i64_1d({1}), i64_1d({3}));

        auto query_pos = std::make_shared<op::v0::Unsqueeze>(
            std::make_shared<op::v4::Range>(i64_0d(0),
                                            std::make_shared<op::v15::Squeeze>(seq_len, i64_1d({0})),
                                            i64_0d(1),
                                            element::i64),
            i64_1d({1}));
        auto limit = std::make_shared<op::v1::Minimum>(
            std::make_shared<op::v1::Add>(
                std::make_shared<op::v1::Add>(
                    query_pos,
                    std::make_shared<op::v1::Reshape>(past_rows, i64_1d({-1, 1, 1, 1}), false)),
                i64_1d({1})),
            std::make_shared<op::v1::Reshape>(total_rows, i64_1d({-1, 1, 1, 1}), false));
        auto mask = std::make_shared<op::v1::Select>(
            std::make_shared<op::v1::GreaterEqual>(key_pos, limit),
            op::v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}),
            op::v0::Constant::create(element::f32, Shape{}, {0.0f}));

        auto perm = i64_1d({0, 2, 1, 3});
        auto q_4d =
            std::make_shared<op::v1::Transpose>(std::make_shared<op::v1::Reshape>(q, i64_1d({0, 0, 3, -1}), true),
                                                perm);
        auto attn = std::make_shared<op::v13::ScaledDotProductAttention>(
            OutputVector{q_4d, cache, value, mask, op::v0::Constant::create(element::f32, Shape{}, {0.25f})},
            false);
        auto output = std::make_shared<op::v1::Reshape>(std::make_shared<op::v1::Transpose>(attn, perm),
                                                        i64_1d({0, 0, 24}),
                                                        true);
        output->set_friendly_name("mla");

        model_ref = std::make_shared<Model>(OutputVector{output, present}, ParameterVector{q, k, past, unused_seqlens});
    }
    manager.register_pass<pass::MultiHeadLatentAttentionDecomposition>();
    check_model = [](const std::shared_ptr<Model>& transformed) {
        bool found_sdpa = false;
        for (const auto& node : transformed->get_ordered_ops()) {
            EXPECT_FALSE(is_type<op::v1::ReduceMax>(node)) << node->get_friendly_name();
            if (auto sdpa = as_type_ptr<op::v13::ScaledDotProductAttention>(node)) {
                found_sdpa = true;
                EXPECT_EQ(sdpa->get_input_partial_shape(1)[2], Dimension(5));
                EXPECT_EQ(sdpa->get_input_partial_shape(2)[2], Dimension(5));
            }
        }
        EXPECT_TRUE(found_sdpa) << "Expected an SDPA over the five valid rows";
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
    {
        auto built = build_mla(c, element::f32);
        built.params[0]->set_partial_shape(Shape{c.batch, c.seq, c.num_heads * c.head_size});
        built.params[1]->set_partial_shape(Shape{c.batch, c.seq, c.head_size});
        model = std::make_shared<Model>(built.mla->outputs(), built.params);
        model->validate_nodes_and_infer_types();
    }
    {
        // Build the expected lowered graph independently of MultiHeadLatentAttentionDecomposition::decompose().
        const auto i64_1d = [](const std::vector<int64_t>& vals) {
            return op::v0::Constant::create(element::i64, Shape{vals.size()}, vals);
        };
        const auto i64_0d = [](int64_t val) {
            return op::v0::Constant::create(element::i64, Shape{}, {val});
        };

        auto q = std::make_shared<op::v0::Parameter>(element::f32, Shape{2, 3, 16});
        auto k = std::make_shared<op::v0::Parameter>(element::f32, Shape{2, 3, 8});
        auto seqlens = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{-1});
        auto total_in = std::make_shared<op::v0::Parameter>(element::i32, PartialShape{1});

        auto seq_len = i64_1d({3});
        auto total = std::make_shared<op::v1::Reshape>(std::make_shared<op::v0::Convert>(total_in, element::i64),
                                                       i64_1d({1}),
                                                       false);
        auto total_rows =
            std::make_shared<op::v1::Add>(std::make_shared<op::v0::Convert>(seqlens, element::i64), i64_1d({1}));
        auto first_prompt = std::make_shared<op::v1::Equal>(seq_len, total);
        auto past_rows = std::make_shared<op::v1::Select>(first_prompt,
                                                          i64_1d({0}),
                                                          std::make_shared<op::v1::Subtract>(total_rows, seq_len));

        auto present = std::make_shared<op::v0::Unsqueeze>(k, i64_1d({1}));
        present->set_friendly_name("mla.1");

        auto row_pos = std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(3), i64_0d(1), element::i64);
        auto valid_rows =
            std::make_shared<op::v1::Less>(std::make_shared<op::v1::Reshape>(row_pos, i64_1d({1, 1, -1, 1}), false),
                                           std::make_shared<op::v1::Reshape>(total_rows, i64_1d({-1, 1, 1, 1}), false));
        auto cache = std::make_shared<op::v1::Select>(valid_rows,
                                                      present,
                                                      op::v0::Constant::create(element::f32, Shape{}, {0.0f}));

        auto key_pos = std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(3), i64_0d(1), element::i64);
        auto query_pos = std::make_shared<op::v0::Unsqueeze>(
            std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(3), i64_0d(1), element::i64),
            i64_1d({1}));
        auto limit = std::make_shared<op::v1::Minimum>(
            std::make_shared<op::v1::Add>(
                std::make_shared<op::v1::Add>(
                    query_pos,
                    std::make_shared<op::v1::Reshape>(past_rows, i64_1d({-1, 1, 1, 1}), false)),
                i64_1d({1})),
            std::make_shared<op::v1::Reshape>(total_rows, i64_1d({-1, 1, 1, 1}), false));
        auto mask = std::make_shared<op::v1::Select>(
            std::make_shared<op::v1::GreaterEqual>(key_pos, limit),
            op::v0::Constant::create(element::f32, Shape{}, {-std::numeric_limits<float>::infinity()}),
            op::v0::Constant::create(element::f32, Shape{}, {0.0f}));

        auto perm = i64_1d({0, 2, 1, 3});
        auto q_4d =
            std::make_shared<op::v1::Transpose>(std::make_shared<op::v1::Reshape>(q, i64_1d({0, 0, 2, -1}), true),
                                                perm);
        // Whole-row value (v_offset=0, v_head_size=head_size=8) reuses `cache` directly with no Slice.
        auto attn = std::make_shared<op::v13::ScaledDotProductAttention>(
            OutputVector{q_4d, cache, cache, mask, op::v0::Constant::create(element::f32, Shape{}, {0.25f})},
            false);
        auto output = std::make_shared<op::v1::Reshape>(std::make_shared<op::v1::Transpose>(attn, perm),
                                                        i64_1d({0, 0, 16}),
                                                        true);
        output->set_friendly_name("mla");

        model_ref = std::make_shared<Model>(OutputVector{output, present}, ParameterVector{q, k, seqlens, total_in});
    }
    auto probe = manager.register_pass<InspectInputs>();
    check_model = [probe](const std::shared_ptr<Model>& transformed) {
        EXPECT_TRUE(probe->called);
        for (const auto& op : transformed->get_ordered_ops()) {
            EXPECT_FALSE(is_type<op::v3::ShapeOf>(op)) << op->get_friendly_name();
            EXPECT_FALSE(is_type<op::v8::Slice>(op)) << op->get_friendly_name();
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

struct CreateSdpaHookCase {
    std::string name;
    float scale;
    bool causal;
    element::Type expected_sdpa_type;
};

class MlaCreateSdpaHookTest : public MlaDecompositionStructureTestsF,
                              public ::testing::WithParamInterface<CreateSdpaHookCase> {};

TEST_P(MlaCreateSdpaHookTest, PassesFiveInputsExpectedPrecisionAndCausalFlag) {
    struct HookPass : pass::MultiHeadLatentAttentionDecomposition {
        bool omit_mask;
        bool called = false;
        bool received_causal = false;
        size_t received_input_count = 0;
        std::vector<element::Type> received_types;
        bool received_zero_scalar_mask = false;

        explicit HookPass(bool omit_mask) : omit_mask(omit_mask) {}

        Output<Node> make_attention_mask(const Output<Node>& key_pos,
                                         const Output<Node>& seq_len,
                                         const Output<Node>& past_rows,
                                         const Output<Node>& total_rows,
                                         const element::Type& type,
                                         bool single_batch) override {
            if (omit_mask) {
                return {};
            }
            return MultiHeadLatentAttentionDecomposition::make_attention_mask(key_pos,
                                                                              seq_len,
                                                                              past_rows,
                                                                              total_rows,
                                                                              type,
                                                                              single_batch);
        }

        Output<Node> create_sdpa(const OutputVector& inputs, bool causal) override {
            called = true;
            received_causal = causal;
            received_input_count = inputs.size();
            received_types.clear();
            for (const auto& in : inputs) {
                received_types.push_back(in.get_element_type());
            }
            if (causal && inputs.size() >= 4) {
                if (const auto mask_c = as_type_ptr<op::v0::Constant>(inputs[3].get_node_shared_ptr())) {
                    received_zero_scalar_mask =
                        mask_c->get_shape().empty() && mask_c->cast_vector<float>() == std::vector<float>{0.0f};
                }
            }
            return MultiHeadLatentAttentionDecomposition::create_sdpa(inputs, causal);
        }
    };

    const auto& p = GetParam();
    const bool wide = p.expected_sdpa_type == element::f32;
    {
        auto q = std::make_shared<op::v0::Parameter>(element::f16, Shape{1, 2, 2});
        auto k = std::make_shared<op::v0::Parameter>(element::f16, Shape{1, 2, 2});
        auto past = op::v0::Constant::create(element::f16, Shape{0}, {});
        auto seqlens = op::v0::Constant::create(element::i32, Shape{1}, {1});
        auto total = op::v0::Constant::create(element::i32, Shape{1}, {2});
        auto mla = std::make_shared<MultiHeadLatentAttention>(OutputVector{q, k, past, seqlens, total},
                                                              MultiHeadLatentAttention::Config{1, 2, 0, p.scale});
        mla->set_friendly_name("mla");
        model = std::make_shared<Model>(mla->outputs(), ParameterVector{q, k});
    }
    {
        const auto i64_1d = [](const std::vector<int64_t>& vals) {
            return op::v0::Constant::create(element::i64, Shape{vals.size()}, vals);
        };
        const auto i64_0d = [](int64_t val) {
            return op::v0::Constant::create(element::i64, Shape{}, {val});
        };
        const auto widen = [&](const Output<Node>& x) -> Output<Node> {
            return wide ? std::make_shared<op::v0::Convert>(x, element::f32)->output(0) : x;
        };

        auto q = std::make_shared<op::v0::Parameter>(element::f16, Shape{1, 2, 2});
        auto k = std::make_shared<op::v0::Parameter>(element::f16, Shape{1, 2, 2});
        auto present = std::make_shared<op::v0::Unsqueeze>(k, i64_1d({1}));
        present->set_friendly_name("mla.1");
        auto cache = std::make_shared<op::v8::Slice>(present, i64_1d({0}), i64_1d({2}), i64_1d({1}), i64_1d({2}));

        Output<Node> sdpa_mask;
        if (p.causal) {
            sdpa_mask = op::v0::Constant::create(p.expected_sdpa_type, Shape{}, {0});
        } else {
            auto key_pos = std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(2), i64_0d(1), element::i64);
            auto query_pos = std::make_shared<op::v0::Unsqueeze>(
                std::make_shared<op::v4::Range>(i64_0d(0), i64_0d(2), i64_0d(1), element::i64),
                i64_1d({1}));
            auto limit = std::make_shared<op::v1::Minimum>(
                std::make_shared<op::v1::Add>(std::make_shared<op::v1::Add>(query_pos, i64_1d({0})), i64_1d({1})),
                i64_1d({2}));
            auto masked = std::make_shared<op::v0::Unsqueeze>(std::make_shared<op::v1::GreaterEqual>(key_pos, limit),
                                                              i64_1d({0, 1}));
            auto neg_inf =
                op::v0::Constant::create(element::f16, Shape{}, {ov::float16(-std::numeric_limits<float>::infinity())});
            auto mask =
                std::make_shared<op::v1::Select>(masked, neg_inf, op::v0::Constant::create(element::f16, Shape{}, {0}));
            sdpa_mask = widen(mask);
        }

        auto perm = i64_1d({0, 2, 1, 3});
        auto q_4d =
            std::make_shared<op::v1::Transpose>(std::make_shared<op::v1::Reshape>(q, i64_1d({0, 0, 1, -1}), true),
                                                perm);
        auto scale_node = op::v0::Constant::create(p.expected_sdpa_type, Shape{}, {p.scale});
        Output<Node> attn = std::make_shared<op::v13::ScaledDotProductAttention>(
            OutputVector{widen(q_4d), widen(cache), widen(cache), sdpa_mask, scale_node},
            p.causal);
        if (wide) {
            attn = std::make_shared<op::v0::Convert>(attn, element::f16);
        }
        auto output =
            std::make_shared<op::v1::Reshape>(std::make_shared<op::v1::Transpose>(attn, perm), i64_1d({0, 0, 2}), true);
        output->set_friendly_name("mla");
        model_ref = std::make_shared<Model>(OutputVector{output, present}, ParameterVector{q, k});
    }

    auto hook = manager.register_pass<HookPass>(p.causal);
    check_model = [hook, p](const std::shared_ptr<Model>& transformed) {
        EXPECT_TRUE(hook->called);
        EXPECT_EQ(hook->received_causal, p.causal);
        EXPECT_EQ(hook->received_input_count, 5U);
        EXPECT_EQ(hook->received_types, std::vector<element::Type>(5, p.expected_sdpa_type));
        if (p.causal) {
            EXPECT_TRUE(hook->received_zero_scalar_mask);
        }
        EXPECT_EQ(transformed->get_output_element_type(0), element::f16);
    };
}

INSTANTIATE_TEST_SUITE_P(MultiHeadLatentAttention,
                         MlaCreateSdpaHookTest,
                         ::testing::Values(CreateSdpaHookCase{"masked_f16", 0.25f, false, element::f16},
                                           CreateSdpaHookCase{"masked_f16_wide_scale", 65536.f, false, element::f32},
                                           CreateSdpaHookCase{"causal_f16", 0.25f, true, element::f16},
                                           CreateSdpaHookCase{"causal_f16_wide_scale", 65536.f, true, element::f32}),
                         [](const ::testing::TestParamInfo<CreateSdpaHookCase>& info) {
                             return info.param.name;
                         });

}  // namespace
