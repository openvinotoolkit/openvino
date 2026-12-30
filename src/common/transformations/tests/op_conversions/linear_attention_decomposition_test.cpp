// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/linear_attention_decomposition.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/broadcast.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/linear_attention.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/reference/linear_attention.hpp"
#include "openvino/runtime/tensor.hpp"

using namespace ov;
using ov::op::v17::LinearAttention;
using Rule = LinearAttention::UpdateRule;

namespace {

struct LaCase {
    std::string name;
    Rule rule;
    size_t q_heads, kv_heads, k_heads;
    size_t dk, dv;
    size_t batch, seq;
    bool past = true;
    bool per_dim_decay = false;
    bool shared_beta = false;
    float scale = 0.0f;
    element::Type type = element::f32;
};

bool uses_decay(Rule r) {
    return r == Rule::GATED || r == Rule::GATED_DELTA;
}

bool uses_beta(Rule r) {
    return r == Rule::DELTA || r == Rule::GATED_DELTA;
}

size_t decay_hidden(const LaCase& c) {
    return c.per_dim_decay ? c.kv_heads * c.dk : c.kv_heads;
}

size_t beta_hidden(const LaCase& c) {
    return c.shared_beta ? 1 : c.kv_heads;
}

// with_states: the model also returns the per-token states output.
std::shared_ptr<Model> make_model(const LaCase& c, bool with_states = true) {
    const auto p = [&](const PartialShape& s) {
        return std::make_shared<op::v0::Parameter>(c.type, s);
    };
    const auto absent = Output<Node>(op::v0::Constant::create(c.type, Shape{0}, {}));
    const Dimension B = c.batch, T = c.seq;
    ParameterVector params{p({B, T, Dimension(c.q_heads), Dimension(c.dk)}),
                           p({B, T, Dimension(c.k_heads), Dimension(c.dk)}),
                           p({B, T, Dimension(c.kv_heads), Dimension(c.dv)})};
    OutputVector args{params[0], params[1], params[2]};
    const auto optional = [&](bool present, const PartialShape& s) {
        if (!present)
            return args.push_back(absent);
        params.push_back(p(s));
        args.push_back(params.back());
    };
    optional(c.past, {B, Dimension(c.kv_heads), Dimension(c.dk), Dimension(c.dv)});
    optional(uses_decay(c.rule),
             c.per_dim_decay ? PartialShape{B, T, Dimension(c.kv_heads), Dimension(c.dk)}
                             : PartialShape{B, T, Dimension(c.kv_heads)});
    optional(uses_beta(c.rule), {B, T, Dimension(beta_hidden(c))});
    const auto la = std::make_shared<LinearAttention>(args, c.rule, c.scale);
    la->set_friendly_name("la");
    OutputVector outputs{la->output(0), la->output(1)};
    if (with_states)
        outputs.push_back(la->output(2));
    return std::make_shared<Model>(outputs, params);
}

// The shared reference kernel (validated against ONNX Runtime by the Template op_reference tests).
void reference(const LaCase& c,
               const std::vector<float>& q,
               const std::vector<float>& k,
               const std::vector<float>& v,
               const std::vector<float>& past,
               const std::vector<float>& decay,
               const std::vector<float>& beta,
               std::vector<double>& out,
               std::vector<double>& state,
               std::vector<double>& states) {
    const ov::reference::LinearAttentionArgs args{
        c.batch,
        c.seq,
        c.q_heads,
        c.k_heads,
        c.kv_heads,
        c.dk,
        c.dv,
        uses_decay(c.rule),
        uses_beta(c.rule),
        c.per_dim_decay,
        c.shared_beta,
        c.scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(c.dk)) : c.scale};
    std::vector<float> o(c.batch * c.seq * std::max(c.q_heads, c.kv_heads) * c.dv);
    std::vector<float> s(c.batch * c.kv_heads * c.dk * c.dv);
    std::vector<float> ss(c.batch * c.seq * c.kv_heads * c.dk * c.dv);
    ov::reference::linear_attention<float, float>(q.data(),
                                                  k.data(),
                                                  v.data(),
                                                  c.past ? past.data() : nullptr,
                                                  uses_decay(c.rule) ? decay.data() : nullptr,
                                                  uses_beta(c.rule) ? beta.data() : nullptr,
                                                  o.data(),
                                                  s.data(),
                                                  ss.data(),
                                                  args);
    out.assign(o.begin(), o.end());
    state.assign(s.begin(), s.end());
    states.assign(ss.begin(), ss.end());
}

std::vector<float> random(size_t n, float lo, float hi, std::mt19937& gen) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> data(n);
    for (auto& x : data)
        x = dist(gen);
    return data;
}

Tensor make_tensor(const element::Type& type, const Shape& shape, std::vector<float>& data) {
    Tensor t(type, shape);
    if (type == element::f32) {
        std::copy(data.begin(), data.end(), t.data<float>());
        return t;
    }
    // Round the inputs through the narrow type so the reference sees the same values.
    for (size_t i = 0; i < data.size(); ++i) {
        if (type == element::f16) {
            t.data<ov::float16>()[i] = ov::float16(data[i]);
            data[i] = static_cast<float>(t.data<ov::float16>()[i]);
        } else {
            t.data<ov::bfloat16>()[i] = ov::bfloat16(data[i]);
            data[i] = static_cast<float>(t.data<ov::bfloat16>()[i]);
        }
    }
    return t;
}

float read(const Tensor& t, size_t i) {
    if (t.get_element_type() == element::f16)
        return static_cast<float>(t.data<ov::float16>()[i]);
    if (t.get_element_type() == element::bf16)
        return static_cast<float>(t.data<ov::bfloat16>()[i]);
    return t.data<float>()[i];
}

// Runs the pass on a clone, for the tests that check the decomposed model by evaluating it or inspecting its nodes.
// The expected graph of the transformation itself is built by hand in LinearAttentionDecompositionGraph.
std::shared_ptr<Model> decomposed(const std::shared_ptr<Model>& model) {
    auto result = model->clone();
    pass::Manager decomposition;
    decomposition.register_pass<pass::LinearAttentionDecomposition>();
    decomposition.run_passes(result);
    for (const auto& op : result->get_ops())
        OPENVINO_ASSERT(!ov::is_type<LinearAttention>(op), "LinearAttention was not decomposed");
    return result;
}

class LinearAttentionDecompositionTest : public ::testing::Test {};

class LinearAttentionDecompositionGraph : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::LinearAttentionDecomposition>();
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CmpValues::ACCURACY);
    }
};

class LinearAttentionDecompositionValues : public LinearAttentionDecompositionTest,
                                           public ::testing::WithParamInterface<LaCase> {};

TEST_P(LinearAttentionDecompositionValues, MatchesOrtReference) {
    const auto& c = GetParam();
    const auto model = make_model(c);
    const auto decomposed_model = decomposed(model);

    std::mt19937 gen(static_cast<unsigned>(std::hash<std::string>{}(c.name)));
    const size_t B = c.batch, T = c.seq;
    auto q = random(B * T * c.q_heads * c.dk, -0.5f, 0.5f, gen);
    auto k = random(B * T * c.k_heads * c.dk, -0.5f, 0.5f, gen);
    auto v = random(B * T * c.kv_heads * c.dv, -0.5f, 0.5f, gen);
    auto past = random(B * c.kv_heads * c.dk * c.dv, -0.5f, 0.5f, gen);
    auto decay = random(B * T * decay_hidden(c), -1.0f, 0.0f, gen);
    auto beta = random(B * T * beta_hidden(c), 0.0f, 1.0f, gen);

    TensorVector inputs{make_tensor(c.type, Shape{B, T, c.q_heads, c.dk}, q),
                        make_tensor(c.type, Shape{B, T, c.k_heads, c.dk}, k),
                        make_tensor(c.type, Shape{B, T, c.kv_heads, c.dv}, v)};
    if (c.past)
        inputs.push_back(make_tensor(c.type, Shape{B, c.kv_heads, c.dk, c.dv}, past));
    if (uses_decay(c.rule))
        inputs.push_back(
            make_tensor(c.type, c.per_dim_decay ? Shape{B, T, c.kv_heads, c.dk} : Shape{B, T, c.kv_heads}, decay));
    if (uses_beta(c.rule))
        inputs.push_back(make_tensor(c.type, Shape{B, T, beta_hidden(c)}, beta));
    TensorVector outputs(3);
    ASSERT_TRUE(decomposed_model->evaluate(outputs, inputs));

    std::vector<double> ref_out, ref_state, ref_states;
    reference(c, q, k, v, past, decay, beta, ref_out, ref_state, ref_states);
    ASSERT_EQ(outputs[0].get_shape(), (Shape{B, T, std::max(c.q_heads, c.kv_heads), c.dv}));
    ASSERT_EQ(outputs[1].get_shape(), (Shape{B, c.kv_heads, c.dk, c.dv}));
    ASSERT_EQ(outputs[2].get_shape(), (Shape{B, T, c.kv_heads, c.dk, c.dv}));
    const double tol = c.type == element::f32 ? 1e-5 : (c.type == element::f16 ? 1e-2 : 5e-2);
    for (size_t i = 0; i < ref_out.size(); ++i)
        ASSERT_NEAR(read(outputs[0], i), ref_out[i], tol * std::max(1.0, std::abs(ref_out[i]))) << "output " << i;
    for (size_t i = 0; i < ref_state.size(); ++i)
        ASSERT_NEAR(read(outputs[1], i), ref_state[i], tol * std::max(1.0, std::abs(ref_state[i]))) << "state " << i;
    for (size_t i = 0; i < ref_states.size(); ++i)
        ASSERT_NEAR(read(outputs[2], i), ref_states[i], tol * std::max(1.0, std::abs(ref_states[i]))) << "states " << i;
}

std::string case_name(const ::testing::TestParamInfo<LaCase>& info) {
    return info.param.name;
}

// {name, rule, Hq, Hkv, Hk, dk, dv, B, T, past, per_dim_decay, shared_beta, scale, type}
INSTANTIATE_TEST_SUITE_P(
    LinearAttention,
    LinearAttentionDecompositionValues,
    ::testing::Values(
        LaCase{"linear", Rule::LINEAR, 2, 2, 2, 4, 4, 1, 3},
        LaCase{"linear_no_past", Rule::LINEAR, 2, 2, 2, 4, 4, 2, 3, false},
        LaCase{"gated_per_head", Rule::GATED, 2, 2, 2, 4, 6, 1, 4},
        LaCase{"gated_per_dim", Rule::GATED, 2, 2, 2, 4, 6, 1, 4, true, true},
        LaCase{"delta_shared_beta", Rule::DELTA, 2, 2, 2, 8, 4, 2, 5, true, false, true},
        LaCase{"gated_delta", Rule::GATED_DELTA, 2, 2, 2, 8, 8, 2, 5},
        LaCase{"gated_delta_gqa", Rule::GATED_DELTA, 4, 2, 2, 8, 16, 2, 5, true, true},
        LaCase{"gated_delta_mqa", Rule::GATED_DELTA, 4, 1, 1, 8, 8, 1, 3},
        LaCase{"gated_delta_inverse_gqa", Rule::GATED_DELTA, 2, 4, 2, 8, 8, 1, 3, true, true},
        LaCase{"gated_delta_shared_keys", Rule::GATED_DELTA, 4, 4, 2, 8, 8, 1, 3},
        LaCase{"gated_delta_decode", Rule::GATED_DELTA, 4, 2, 2, 16, 16, 2, 1},
        LaCase{"gated_delta_no_past", Rule::GATED_DELTA, 4, 2, 2, 8, 8, 2, 4, false},
        LaCase{"gated_delta_explicit_scale", Rule::GATED_DELTA, 2, 2, 2, 8, 8, 1, 3, true, false, false, 0.7f},
        LaCase{"gated_delta_long", Rule::GATED_DELTA, 2, 2, 2, 32, 32, 1, 33},
        LaCase{"gated_delta_empty_sequence", Rule::GATED_DELTA, 2, 2, 2, 4, 4, 1, 0},
        LaCase{"linear_empty_sequence_no_past", Rule::LINEAR, 4, 2, 2, 4, 4, 2, 0, false},
        LaCase{"gated_delta_f16", Rule::GATED_DELTA, 4, 2, 2, 8, 8, 1, 4, true, false, false, 0.0f, element::f16},
        LaCase{"delta_bf16", Rule::DELTA, 2, 2, 2, 8, 8, 1, 4, true, false, false, 0.0f, element::bf16}),
    case_name);

// The scale multiplies the f32 readout, so it cannot overflow the query: 1e30 * (1e30 * 1e-30) stays finite.
TEST_F(LinearAttentionDecompositionTest, ScaleAppliesToReadoutNotQuery) {
    const LaCase c{"scale_range", Rule::LINEAR, 1, 1, 1, 1, 1, 1, 1, true, false, false, 1.0e30f};
    const auto decomposed_model = decomposed(make_model(c));
    TensorVector inputs{Tensor(element::f32, Shape{1, 1, 1, 1}),
                        Tensor(element::f32, Shape{1, 1, 1, 1}),
                        Tensor(element::f32, Shape{1, 1, 1, 1}),
                        Tensor(element::f32, Shape{1, 1, 1, 1})};
    inputs[0].data<float>()[0] = 1.0e30f;
    inputs[1].data<float>()[0] = 0.0f;
    inputs[2].data<float>()[0] = 0.0f;
    inputs[3].data<float>()[0] = 1.0e-30f;
    TensorVector outputs(3);
    ASSERT_TRUE(decomposed_model->evaluate(outputs, inputs));
    ASSERT_TRUE(std::isfinite(outputs[0].data<float>()[0]));
    EXPECT_NEAR(outputs[0].data<float>()[0] / 1.0e30, 1.0, 1e-5);
}

// Every node the pass creates, including the Loop body, carries the LinearAttention runtime info, and the outputs
// keep its name.
TEST_F(LinearAttentionDecompositionTest, KeepsRuntimeInfoAndNames) {
    const LaCase c{"rt", Rule::GATED_DELTA, 4, 2, 2, 8, 8, 1, 3, false};
    const auto model = make_model(c);
    for (const auto& op : model->get_ops()) {
        if (ov::is_type<LinearAttention>(op))
            op->get_rt_info()["la_marker"] = std::string("kept");
    }
    const auto decomposed_model = decomposed(model);

    const auto check_marker = [](const std::shared_ptr<Model>& m) {
        for (const auto& op : m->get_ops()) {
            if (ov::is_type<op::v0::Parameter>(op) || ov::is_type<op::v0::Result>(op))
                continue;
            EXPECT_EQ(op->get_rt_info().count("la_marker"), 1u)
                << op->get_type_name() << " " << op->get_friendly_name();
        }
    };
    size_t loops = 0;
    check_marker(decomposed_model);
    for (const auto& op : decomposed_model->get_ops()) {
        if (const auto loop = ov::as_type_ptr<op::v5::Loop>(op)) {
            ++loops;
            check_marker(loop->get_function());
        }
    }
    EXPECT_EQ(loops, 1u);
    EXPECT_EQ(decomposed_model->output(0).get_node_shared_ptr()->input_value(0).get_node()->get_friendly_name(), "la");
    EXPECT_EQ(decomposed_model->output(1).get_node_shared_ptr()->input_value(0).get_node()->get_friendly_name(),
              "la.1");
    EXPECT_EQ(decomposed_model->output(2).get_node_shared_ptr()->input_value(0).get_node()->get_friendly_name(),
              "la.2");
}

// An unused `states` output is not built: the Loop only concatenates the readout and returns the final state.
TEST_F(LinearAttentionDecompositionTest, UnusedStatesAreNotBuilt) {
    const LaCase c{"no_states", Rule::GATED_DELTA, 4, 2, 2, 8, 8, 1, 3};
    const auto decomposed_model = decomposed(make_model(c, false));
    size_t loops = 0;
    for (const auto& op : decomposed_model->get_ops()) {
        if (const auto loop = ov::as_type_ptr<op::v5::Loop>(op)) {
            ++loops;
            EXPECT_EQ(loop->get_output_size(), 2u);
        }
    }
    EXPECT_EQ(loops, 1u);
}

// The expected graph is written out by hand (not produced by the pass): LINEAR, no past state, no states output.
// ACCURACY additionally evaluates both graphs on random inputs.
TEST_F(LinearAttentionDecompositionGraph, LinearDecomposition) {
    const LaCase c{"graph", Rule::LINEAR, 2, 2, 2, 4, 4, 1, 3, false};
    model = make_model(c, false);

    {
        const auto f32 = element::f32;
        const auto i64 = [](const std::vector<int64_t>& values) {
            return op::v0::Constant::create(element::i64, Shape{values.size()}, values);
        };
        const auto q_in = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, 3, 2, 4});
        const auto k_in = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, 3, 2, 4});
        const auto v_in = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, 3, 2, 4});

        const auto query = std::make_shared<op::v1::Reshape>(q_in, i64({0, 0, 2, 1, 4}), true);
        const auto key = std::make_shared<op::v1::Reshape>(k_in, i64({0, 0, 2, 4, 1}), true);
        const auto value = std::make_shared<op::v1::Reshape>(v_in, i64({0, 0, 2, 1, 4}), true);

        const auto shape = std::make_shared<op::v3::ShapeOf>(query);
        const auto batch = std::make_shared<op::v8::Gather>(shape, i64({0}), i64({0}));
        const auto state_shape = std::make_shared<op::v0::Concat>(OutputVector{batch, i64({1, 2, 4, 4})}, 0);
        const auto state =
            std::make_shared<op::v3::Broadcast>(op::v0::Constant::create(f32, Shape{}, {0.0f}), state_shape);

        const auto body_q = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, 1, 2, 1, 4});
        const auto body_k = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, 1, 2, 4, 1});
        const auto body_v = std::make_shared<op::v0::Parameter>(f32, PartialShape{1, 1, 2, 1, 4});
        const auto body_s = std::make_shared<op::v0::Parameter>(f32, PartialShape{-1, 1, 2, 4, 4});
        const auto new_s = std::make_shared<op::v1::Add>(body_s, std::make_shared<op::v1::Multiply>(body_k, body_v));
        const auto body_o = std::make_shared<op::v0::MatMul>(body_q, new_s);
        const auto body = std::make_shared<Model>(
            ResultVector{std::make_shared<op::v0::Result>(op::v0::Constant::create(element::boolean, Shape{1}, {true})),
                         std::make_shared<op::v0::Result>(new_s),
                         std::make_shared<op::v0::Result>(body_o)},
            ParameterVector{body_q, body_k, body_v, body_s});

        const auto seq_len = std::make_shared<op::v8::Gather>(shape, i64({1}), i64({0}));
        const auto loop =
            std::make_shared<op::v5::Loop>(seq_len, op::v0::Constant::create(element::boolean, Shape{1}, {true}));
        loop->set_function(body);
        loop->set_special_body_ports({-1, 0});
        loop->set_sliced_input(body_q, query, 0, 1, 1, -1, 1);
        loop->set_sliced_input(body_k, key, 0, 1, 1, -1, 1);
        loop->set_sliced_input(body_v, value, 0, 1, 1, -1, 1);
        loop->set_merged_input(body_s, state, new_s);
        const auto readout = loop->get_concatenated_slices(body_o, 0, 1, 1, -1, 1);
        const auto final_state = loop->get_iter_value(new_s, -1);

        const auto scaled = std::make_shared<op::v1::Multiply>(readout, op::v0::Constant::create(f32, Shape{}, {0.5f}));
        const auto output = std::make_shared<op::v1::Reshape>(scaled, i64({0, 0, 2, 4}), true);
        const auto present = std::make_shared<op::v0::Squeeze>(final_state, i64({1}));
        model_ref = std::make_shared<Model>(OutputVector{output, present}, ParameterVector{q_in, k_in, v_in});
    }
}

// A plugin that implements the op natively keeps it through the transformation callback; with model_ref unset the
// whole graph is compared with its original clone.
TEST_F(LinearAttentionDecompositionGraph, SkippedByCallback) {
    model = make_model({"cb", Rule::LINEAR, 2, 2, 2, 4, 4, 1, 3});
    manager.get_pass_config()->set_callback<pass::LinearAttentionDecomposition>([](const std::shared_ptr<const Node>&) {
        return true;
    });
}

}  // namespace
