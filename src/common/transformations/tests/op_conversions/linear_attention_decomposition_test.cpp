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
#include "openvino/op/constant.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/runtime/tensor.hpp"

using namespace ov;
using ov::op::internal::LinearAttention;
using Rule = ov::op::internal::LinearAttentionUpdateRule;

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

std::shared_ptr<Model> make_model(const LaCase& c) {
    const auto p = [&](const PartialShape& s) {
        return std::make_shared<op::v0::Parameter>(c.type, s);
    };
    const auto absent = Output<Node>(op::v0::Constant::create(c.type, Shape{0}, {}));
    const Dimension B = c.batch, T = c.seq;
    ParameterVector params{p({B, T, Dimension(c.q_heads * c.dk)}),
                           p({B, T, Dimension(c.k_heads * c.dk)}),
                           p({B, T, Dimension(c.kv_heads * c.dv)})};
    OutputVector args{params[0], params[1], params[2]};
    const auto optional = [&](bool present, const PartialShape& s) {
        if (!present)
            return args.push_back(absent);
        params.push_back(p(s));
        args.push_back(params.back());
    };
    optional(c.past, {B, Dimension(c.kv_heads), Dimension(c.dk), Dimension(c.dv)});
    optional(uses_decay(c.rule), {B, T, Dimension(decay_hidden(c))});
    optional(uses_beta(c.rule), {B, T, Dimension(beta_hidden(c))});
    const auto la = std::make_shared<LinearAttention>(
        args,
        LinearAttention::Config{static_cast<int64_t>(c.q_heads), static_cast<int64_t>(c.kv_heads), c.rule, c.scale});
    la->set_friendly_name("la");
    return std::make_shared<Model>(la->outputs(), params);
}

// float64 reference of the ONNX Runtime LinearAttention CPU kernel.
void reference(const LaCase& c,
               const std::vector<float>& q,
               const std::vector<float>& k,
               const std::vector<float>& v,
               const std::vector<float>& past,
               const std::vector<float>& decay,
               const std::vector<float>& beta,
               std::vector<double>& out,
               std::vector<double>& state) {
    const size_t Hq = c.q_heads, Hkv = c.kv_heads, Hk = c.k_heads, dk = c.dk, dv = c.dv, T = c.seq;
    const size_t out_heads = std::max(Hq, Hkv);
    const double scale = c.scale == 0.0f ? 1.0 / std::sqrt(static_cast<double>(dk)) : c.scale;
    out.assign(c.batch * T * out_heads * dv, 0.0);
    state.assign(c.batch * Hkv * dk * dv, 0.0);
    if (c.past)
        std::copy(past.begin(), past.end(), state.begin());
    for (size_t b = 0; b < c.batch; ++b) {
        for (size_t h = 0; h < Hkv; ++h) {
            double* S = &state[(b * Hkv + h) * dk * dv];
            const size_t hk = h / (Hkv / Hk);
            for (size_t t = 0; t < T; ++t) {
                const float* kt = &k[((b * T + t) * Hk + hk) * dk];
                const float* vt = &v[((b * T + t) * Hkv + h) * dv];
                if (uses_decay(c.rule)) {
                    for (size_t i = 0; i < dk; ++i) {
                        const size_t g = c.per_dim_decay ? h * dk + i : h;
                        const double e = std::exp(static_cast<double>(decay[(b * T + t) * decay_hidden(c) + g]));
                        for (size_t j = 0; j < dv; ++j)
                            S[i * dv + j] *= e;
                    }
                }
                std::vector<double> u(vt, vt + dv);
                if (uses_beta(c.rule)) {
                    const double bt = beta[(b * T + t) * beta_hidden(c) + (c.shared_beta ? 0 : h)];
                    for (size_t j = 0; j < dv; ++j) {
                        double r = 0.0;
                        for (size_t i = 0; i < dk; ++i)
                            r += S[i * dv + j] * kt[i];
                        u[j] = bt * (vt[j] - r);
                    }
                }
                for (size_t i = 0; i < dk; ++i)
                    for (size_t j = 0; j < dv; ++j)
                        S[i * dv + j] += kt[i] * u[j];
                const auto read = [&](size_t hq, size_t ho) {
                    const float* qt = &q[((b * T + t) * Hq + hq) * dk];
                    for (size_t j = 0; j < dv; ++j) {
                        double o = 0.0;
                        for (size_t i = 0; i < dk; ++i)
                            o += qt[i] * S[i * dv + j];
                        out[((b * T + t) * out_heads + ho) * dv + j] = scale * o;
                    }
                };
                if (Hq >= Hkv) {
                    for (size_t g = 0; g < Hq / Hkv; ++g)
                        read(h * (Hq / Hkv) + g, h * (Hq / Hkv) + g);
                } else {
                    read(h * Hq / Hkv, h);
                }
            }
        }
    }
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

// The expected graph is the pass's own decomposition; the numeric oracle validates it and the fixture checks that
// the pass reproduces it.
std::shared_ptr<Model> decomposed(const std::shared_ptr<Model>& model) {
    auto ref = model->clone();
    pass::Manager ref_manager;
    ref_manager.register_pass<pass::LinearAttentionDecomposition>();
    ref_manager.run_passes(ref);
    for (const auto& op : ref->get_ops())
        OPENVINO_ASSERT(!ov::is_type<LinearAttention>(op), "LinearAttention was not decomposed");
    return ref;
}

class LinearAttentionDecompositionTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<pass::LinearAttentionDecomposition>();
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }
};

class LinearAttentionDecompositionValues : public LinearAttentionDecompositionTest,
                                           public ::testing::WithParamInterface<LaCase> {};

TEST_P(LinearAttentionDecompositionValues, MatchesOrtReference) {
    const auto& c = GetParam();
    model = make_model(c);
    model_ref = decomposed(model);

    std::mt19937 gen(static_cast<unsigned>(std::hash<std::string>{}(c.name)));
    const size_t B = c.batch, T = c.seq;
    auto q = random(B * T * c.q_heads * c.dk, -0.5f, 0.5f, gen);
    auto k = random(B * T * c.k_heads * c.dk, -0.5f, 0.5f, gen);
    auto v = random(B * T * c.kv_heads * c.dv, -0.5f, 0.5f, gen);
    auto past = random(B * c.kv_heads * c.dk * c.dv, -0.5f, 0.5f, gen);
    auto decay = random(B * T * decay_hidden(c), -1.0f, 0.0f, gen);
    auto beta = random(B * T * beta_hidden(c), 0.0f, 1.0f, gen);

    TensorVector inputs{make_tensor(c.type, Shape{B, T, c.q_heads * c.dk}, q),
                        make_tensor(c.type, Shape{B, T, c.k_heads * c.dk}, k),
                        make_tensor(c.type, Shape{B, T, c.kv_heads * c.dv}, v)};
    if (c.past)
        inputs.push_back(make_tensor(c.type, Shape{B, c.kv_heads, c.dk, c.dv}, past));
    if (uses_decay(c.rule))
        inputs.push_back(make_tensor(c.type, Shape{B, T, decay_hidden(c)}, decay));
    if (uses_beta(c.rule))
        inputs.push_back(make_tensor(c.type, Shape{B, T, beta_hidden(c)}, beta));
    TensorVector outputs(2);
    ASSERT_TRUE(model_ref->evaluate(outputs, inputs));

    std::vector<double> ref_out, ref_state;
    reference(c, q, k, v, past, decay, beta, ref_out, ref_state);
    ASSERT_EQ(outputs[0].get_shape(), (Shape{B, T, std::max(c.q_heads, c.kv_heads) * c.dv}));
    ASSERT_EQ(outputs[1].get_shape(), (Shape{B, c.kv_heads, c.dk, c.dv}));
    const double tol = c.type == element::f32 ? 1e-5 : (c.type == element::f16 ? 1e-2 : 5e-2);
    for (size_t i = 0; i < ref_out.size(); ++i)
        ASSERT_NEAR(read(outputs[0], i), ref_out[i], tol * std::max(1.0, std::abs(ref_out[i]))) << "output " << i;
    for (size_t i = 0; i < ref_state.size(); ++i)
        ASSERT_NEAR(read(outputs[1], i), ref_state[i], tol * std::max(1.0, std::abs(ref_state[i]))) << "state " << i;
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
    model = make_model(c);
    model_ref = decomposed(model);
    TensorVector inputs{Tensor(element::f32, Shape{1, 1, 1}),
                        Tensor(element::f32, Shape{1, 1, 1}),
                        Tensor(element::f32, Shape{1, 1, 1}),
                        Tensor(element::f32, Shape{1, 1, 1, 1})};
    inputs[0].data<float>()[0] = 1.0e30f;
    inputs[1].data<float>()[0] = 0.0f;
    inputs[2].data<float>()[0] = 0.0f;
    inputs[3].data<float>()[0] = 1.0e-30f;
    TensorVector outputs(2);
    ASSERT_TRUE(model_ref->evaluate(outputs, inputs));
    ASSERT_TRUE(std::isfinite(outputs[0].data<float>()[0]));
    EXPECT_NEAR(outputs[0].data<float>()[0] / 1.0e30, 1.0, 1e-5);
}

// Every node the pass creates, including the Loop body, carries the LinearAttention runtime info, and the outputs
// keep its name.
TEST_F(LinearAttentionDecompositionTest, KeepsRuntimeInfoAndNames) {
    const LaCase c{"rt", Rule::GATED_DELTA, 4, 2, 2, 8, 8, 1, 3, false};
    model = make_model(c);
    for (const auto& op : model->get_ops()) {
        if (ov::is_type<LinearAttention>(op))
            op->get_rt_info()["la_marker"] = std::string("kept");
    }
    model_ref = decomposed(model);

    const auto check_marker = [](const std::shared_ptr<Model>& m) {
        for (const auto& op : m->get_ops()) {
            if (ov::is_type<op::v0::Parameter>(op) || ov::is_type<op::v0::Result>(op))
                continue;
            EXPECT_EQ(op->get_rt_info().count("la_marker"), 1u)
                << op->get_type_name() << " " << op->get_friendly_name();
        }
    };
    size_t loops = 0;
    check_marker(model_ref);
    for (const auto& op : model_ref->get_ops()) {
        if (const auto loop = ov::as_type_ptr<op::v5::Loop>(op)) {
            ++loops;
            check_marker(loop->get_function());
        }
    }
    EXPECT_EQ(loops, 1u);
    EXPECT_EQ(model_ref->output(0).get_node_shared_ptr()->input_value(0).get_node()->get_friendly_name(), "la");
    EXPECT_EQ(model_ref->output(1).get_node_shared_ptr()->input_value(0).get_node()->get_friendly_name(), "la.1");
}

// A plugin that implements the op natively keeps it through the transformation callback; with model_ref unset the
// whole graph is compared with its original clone.
TEST_F(LinearAttentionDecompositionTest, SkippedByCallback) {
    model = make_model({"cb", Rule::LINEAR, 2, 2, 2, 4, 4, 1, 3});
    manager.get_pass_config()->set_callback<pass::LinearAttentionDecomposition>([](const std::shared_ptr<const Node>&) {
        return true;
    });
}

}  // namespace
