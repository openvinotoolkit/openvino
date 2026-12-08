// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/split_sdpa_concat_fusion.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <numeric>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "openvino/op/variadic_split.hpp"

using namespace ov;
namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v13 = ov::op::v13;

namespace {

enum class Extra { None, Scale, MaskScale };

struct SplitSDPACase {
    Shape q, kv;  // full (pre-split) shapes, sequence axis = rank - 2
    size_t chunks;  // number of equal chunks the sequence axis is cut into
    bool variadic = true;  // VariadicSplit (FE aten::split_with_sizes) vs Split
    bool causal = false;  // causal flag given to every chunk's SDPA
    bool transpose_out = true;  // per-chunk Transpose(0, 2, 1, 3) before the Concat (HF sdpa_attention_forward)
    Extra extra = Extra::MaskScale;  // optional SDPA inputs: none, scale only, or mask + scale
    bool head_transpose = false;  // q/k/v = Unsqueeze(Transpose([S, H, E], {1, 0, 2}), 0), Qwen-VL vision attention
};

std::shared_ptr<Node> split_seq(const Output<Node>& x, size_t chunks, bool variadic) {
    const auto rank = static_cast<int64_t>(x.get_shape().size());
    const auto axis = v0::Constant::create(element::i64, Shape{}, {rank - 2});
    if (!variadic) {
        return std::make_shared<v1::Split>(x, axis, chunks);
    }
    const auto len = static_cast<int64_t>(x.get_shape()[rank - 2] / chunks);
    const auto lengths = v0::Constant::create(element::i64, Shape{chunks}, std::vector<int64_t>(chunks, len));
    return std::make_shared<v1::VariadicSplit>(x, axis, lengths);
}

// Each SDPA gets its own scalar mask/scale Constant, as the PyTorch frontend emits them.
OutputVector extra_inputs(Extra extra) {
    OutputVector in;
    if (extra == Extra::MaskScale) {
        in.push_back(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    }
    if (extra == Extra::MaskScale || extra == Extra::Scale) {
        in.push_back(v0::Constant::create(element::f32, Shape{}, {0.125f}));
    }
    return in;
}

std::shared_ptr<v13::ScaledDotProductAttention> make_sdpa(const Output<Node>& q,
                                                          const Output<Node>& k,
                                                          const Output<Node>& v,
                                                          const SplitSDPACase& c) {
    OutputVector in{q, k, v};
    const auto extra = extra_inputs(c.extra);
    if (c.extra == Extra::Scale)  // scale needs the mask input slot
        in.push_back(v0::Constant::create(element::f32, Shape{}, {0.0f}));
    in.insert(in.end(), extra.begin(), extra.end());
    return std::make_shared<v13::ScaledDotProductAttention>(in, c.causal);
}

Output<Node> to_seq_major(const Output<Node>& x) {
    return std::make_shared<v1::Transpose>(x, v0::Constant::create(element::i64, Shape{4}, {0, 2, 1, 3}));
}

// Parameter of the case; with head_transpose the [1, H, S, E] operand is built from a [S, H, E] Parameter.
std::shared_ptr<v0::Parameter> make_param(const Shape& shape, const SplitSDPACase& c) {
    return std::make_shared<v0::Parameter>(element::f32,
                                           c.head_transpose ? Shape{shape[2], shape[1], shape[3]} : shape);
}

Output<Node> operand(const std::shared_ptr<v0::Parameter>& p, const SplitSDPACase& c) {
    if (!c.head_transpose) {
        return p;
    }
    const auto t = std::make_shared<v1::Transpose>(p, v0::Constant::create(element::i64, Shape{3}, {1, 0, 2}));
    return std::make_shared<v0::Unsqueeze>(t, v0::Constant::create(element::i64, Shape{}, {0}));
}

std::shared_ptr<Model> make_original(const SplitSDPACase& c) {
    const auto q = make_param(c.q, c);
    const auto k = make_param(c.kv, c);
    const auto v = make_param(c.kv, c);
    const auto qs = split_seq(operand(q, c), c.chunks, c.variadic);
    const auto ks = split_seq(operand(k, c), c.chunks, c.variadic);
    const auto vs = split_seq(operand(v, c), c.chunks, c.variadic);
    OutputVector parts;
    for (size_t i = 0; i < c.chunks; ++i) {
        const auto sdpa = make_sdpa(qs->output(i), ks->output(i), vs->output(i), c);
        parts.push_back(c.transpose_out ? to_seq_major(sdpa) : sdpa->output(0));
    }
    const auto rank = static_cast<int64_t>(c.q.size());
    const auto concat = std::make_shared<v0::Concat>(parts, c.transpose_out ? 1 : rank - 2);
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Relu>(concat)}, ParameterVector{q, k, v});
}

std::shared_ptr<Model> make_reference(const SplitSDPACase& c, bool absorb_head = true) {
    const auto q = make_param(c.q, c);
    const auto k = make_param(c.kv, c);
    const auto v = make_param(c.kv, c);
    const auto i64 = [](const std::vector<int64_t>& values) {
        return v0::Constant::create(element::i64, Shape{values.size()}, values);
    };
    // chunk-major [N, P, L, E]; with head_transpose and absorb_head the Reshape goes on [S, H, E] and the
    // transposes merge; with absorb_head = false the Reshape follows the existing head transpose instead
    const auto chunk_major = [&](const std::shared_ptr<v0::Parameter>& x, const Shape& s) -> Output<Node> {
        const auto b = std::accumulate(s.begin(), s.end() - 2, int64_t{1}, std::multiplies<int64_t>());
        const auto n = static_cast<int64_t>(c.chunks);
        const auto len = static_cast<int64_t>(s[s.size() - 2]) / n;
        const auto e = static_cast<int64_t>(s.back());
        const auto operand_out = c.head_transpose && !absorb_head ? operand(x, c) : Output<Node>{x};
        if (c.head_transpose && absorb_head) {
            const auto r = std::make_shared<v1::Reshape>(x, i64({n, len, static_cast<int64_t>(s[1]), e}), false);
            return std::make_shared<v1::Transpose>(r, i64({0, 2, 1, 3}));
        }
        const auto r = std::make_shared<v1::Reshape>(operand_out, i64({b, n, len, e}), false);
        return std::make_shared<v1::Transpose>(r, i64({1, 0, 2, 3}));
    };
    const auto sdpa = make_sdpa(chunk_major(q, c.q), chunk_major(k, c.kv), chunk_major(v, c.kv), c);
    Shape out_shape = c.q;
    out_shape.back() = c.kv.back();
    if (c.transpose_out) {
        std::swap(out_shape[1], out_shape[2]);
    }
    const auto ordered = std::make_shared<v1::Transpose>(
        sdpa,
        i64(c.transpose_out ? std::vector<int64_t>{0, 2, 1, 3} : std::vector<int64_t>{1, 0, 2, 3}));
    const auto out =
        std::make_shared<v1::Reshape>(ordered, i64(std::vector<int64_t>(out_shape.begin(), out_shape.end())), false);
    return std::make_shared<Model>(OutputVector{std::make_shared<v0::Relu>(out)}, ParameterVector{q, k, v});
}

class SplitSDPAConcatFusionTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::SplitSDPAConcatFusion>();
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    }
};

}  // namespace

// Qwen3-VL vision attention on 4 equal images (transformers sdpa backend, per-image loop).
TEST_F(SplitSDPAConcatFusionTest, VisionPerImageLoop) {
    const SplitSDPACase c{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    model = make_original(c);
    model_ref = make_reference(c);
}

// Same, with the upstream q/k/v layout: [S, H, E] -> transpose(0, 1) -> unsqueeze(0); the head transpose is absorbed.
TEST_F(SplitSDPAConcatFusionTest, VisionPerImageLoopHeadTranspose) {
    SplitSDPACase c{{1, 4, 48, 8}, {1, 4, 48, 8}, 4};
    c.head_transpose = true;
    model = make_original(c);
    model_ref = make_reference(c);
}

// Embed size 1 makes unit-dim axes ambiguous to role-match, so the head transpose is kept
// (the embed != 1 guard); fusion still happens through the non-absorbing path on [1, H, S, 1].
TEST_F(SplitSDPAConcatFusionTest, HeadTransposeEmbedSizeOneNotAbsorbed) {
    SplitSDPACase c{{1, 4, 12, 1}, {1, 4, 12, 1}, 3};
    c.head_transpose = true;
    model = make_original(c);
    model_ref = make_reference(c, /*absorb_head = */ false);
}

TEST_F(SplitSDPAConcatFusionTest, SplitRank3NoTransposeNoMask) {
    SplitSDPACase c{{2, 24, 8}, {2, 24, 8}, 3, false};
    c.transpose_out = false;
    c.extra = Extra::None;
    model = make_original(c);
    model_ref = make_reference(c);
}

TEST_F(SplitSDPAConcatFusionTest, CausalCrossLengthScaleOnly) {
    SplitSDPACase c{{1, 2, 12, 8}, {1, 2, 15, 8}, 3};
    c.causal = true;
    c.extra = Extra::Scale;
    model = make_original(c);
    model_ref = make_reference(c);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeUnequalChunks) {
    const SplitSDPACase c{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    const auto build = [&] {
        const auto q = std::make_shared<v0::Parameter>(element::f32, c.q);
        const auto axis = v0::Constant::create(element::i64, Shape{}, {2});
        const auto lengths = v0::Constant::create(element::i64, Shape{2}, {5, 7});
        const auto qs = std::make_shared<v1::VariadicSplit>(q, axis, lengths);
        OutputVector parts;
        for (size_t i = 0; i < 2; ++i) {
            parts.push_back(make_sdpa(qs->output(i), qs->output(i), qs->output(i), c));
        }
        return std::make_shared<Model>(OutputVector{std::make_shared<v0::Concat>(parts, 2)}, ParameterVector{q});
    };
    model = build();
}

TEST_F(SplitSDPAConcatFusionTest, NegativeDifferentScales) {
    const SplitSDPACase c{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(c);
    auto sdpa = model->get_result()->input_value(0).get_node()->input_value(0).get_node()->input_value(1).get_node();
    sdpa = sdpa->input_value(0).get_node();  // Transpose -> SDPA
    ASSERT_TRUE(ov::is_type<v13::ScaledDotProductAttention>(sdpa));
    sdpa->input(4).replace_source_output(v0::Constant::create(element::f32, Shape{}, {0.5f}));
}

TEST_F(SplitSDPAConcatFusionTest, NegativeConcatOrderSwapped) {
    const SplitSDPACase c{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(c);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    const auto first = concat->input_value(0);
    concat->input(0).replace_source_output(concat->input_value(1));
    concat->input(1).replace_source_output(first);
}

TEST_F(SplitSDPAConcatFusionTest, NegativeChunkHasOtherConsumer) {
    const SplitSDPACase c{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(c);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    model->add_results({std::make_shared<v0::Result>(concat->input_value(0))});
}

TEST_F(SplitSDPAConcatFusionTest, NegativePerChunkMask) {
    const SplitSDPACase c{{1, 2, 12, 8}, {1, 2, 12, 8}, 2};
    model = make_original(c);
    const auto concat = model->get_result()->input_value(0).get_node()->input_value(0).get_node_shared_ptr();
    for (size_t i = 0; i < 2; ++i) {
        const auto sdpa = concat->input_value(i).get_node()->input_value(0).get_node();
        const auto mask = std::make_shared<v0::Parameter>(element::f32, Shape{1, 1, 6, 6});
        sdpa->input(3).replace_source_output(mask);
        model->add_parameters({mask});
    }
    model->validate_nodes_and_infer_types();
}

TEST_F(SplitSDPAConcatFusionTest, NegativeSplitOnHeadAxis) {
    const SplitSDPACase c{{1, 4, 12, 8}, {1, 4, 12, 8}, 2};
    const auto q = std::make_shared<v0::Parameter>(element::f32, c.q);
    const auto qs = std::make_shared<v1::Split>(q, v0::Constant::create(element::i64, Shape{}, {1}), 2);
    OutputVector parts;
    for (size_t i = 0; i < 2; ++i) {
        parts.push_back(make_sdpa(qs->output(i), qs->output(i), qs->output(i), c));
    }
    model = std::make_shared<Model>(OutputVector{std::make_shared<v0::Concat>(parts, 1)}, ParameterVector{q});
}
