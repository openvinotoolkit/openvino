// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "op_test_utils.hpp"
#include "openvino/op/gated_delta_net.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/split.hpp"
#include "utils.hpp"

namespace {

using namespace ov::op;

enum class QkSlices { Adjacent, Offset, Gap, Strided, SeparateSources, ExplicitShape };
class GGUFQkNormalization : public testing::TestWithParam<QkSlices> {};

// eps^2 underflows to a subnormal, so the translator keeps ggml's explicit normalization.
TEST_P(GGUFQkNormalization, PreservesIndependentRowsAndClamp) {
    constexpr float eps = 1e-20f;
    constexpr int64_t batch = 2, heads = 2, width = 4, features = 4 * heads * width;
    const auto layout = GetParam();
    const auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{batch, 1, -1, features});
    x->set_friendly_name("x");
    ov::ParameterVector parameters{x};
    ov::Output<ov::Node> k_source = x;
    if (layout == QkSlices::SeparateSources) {
        const auto y = std::make_shared<v0::Parameter>(ov::element::f32, x->get_partial_shape());
        y->set_friendly_name("y");
        parameters.push_back(y);
        k_source = y;
    }
    const int64_t step = layout == QkSlices::Strided ? 2 : 1;
    const int64_t first = layout == QkSlices::Offset ? width : 0;
    const int64_t middle = first + step * heads * width;
    const int64_t k_first = middle + (layout == QkSlices::Gap ? width : 0);
    const auto slice = [&](const ov::Output<ov::Node>& input, int64_t begin) {
        return std::make_shared<v8::Slice>(input,
                                           v0::Constant::create(ov::element::i64, {1}, {begin}),
                                           v0::Constant::create(ov::element::i64, {1}, {begin + step * heads * width}),
                                           v0::Constant::create(ov::element::i64, {1}, {step}),
                                           v0::Constant::create(ov::element::i64, {1}, {3}));
    };
    const bool special_zero = layout != QkSlices::ExplicitShape;
    const auto shape =
        v0::Constant::create<int64_t>(ov::element::i64, {4}, {special_zero ? 0 : batch, -1, heads, width});
    const auto q = std::make_shared<v1::Reshape>(slice(x, first), shape, special_zero);
    const auto k = std::make_shared<v1::Reshape>(slice(k_source, k_first), shape, special_zero);
    const ov::PartialShape qkv_shape{batch, -1, heads, width}, gate_shape{batch, -1, heads, 1};
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_GATED_DELTA_NET",
        std::vector<ov_gguf_test::TensorDesc>{{"q", ov::element::f32, qkv_shape},
                                              {"k", ov::element::f32, qkv_shape},
                                              {"v", ov::element::f32, qkv_shape},
                                              {"g", ov::element::f32, gate_shape},
                                              {"beta", ov::element::f32, gate_shape},
                                              {"state", ov::element::f32, {batch, heads, width, width}}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"out", ov::element::f32, qkv_shape},
        std::map<std::string, ov::Any>{{"split_outputs", true}, {"fuse_qk_l2norm", true}, {"qk_l2_norm_eps", eps}});
    auto values = std::make_shared<ov::frontend::gguf::TensorMap>();
    for (const auto& entry : decoder->get_model_inputs())
        values->emplace(entry.first, entry.second);
    values->at("q") = q;
    values->at("k") = k;
    const ov::frontend::gguf::NodeContext context(decoder, values);
    const auto outputs = ov::frontend::gguf::op::translate_gated_delta_net(context);
    const auto gdn = ov::as_type_ptr<internal::GatedDeltaNet>(outputs[0].get_node_shared_ptr());
    ASSERT_NE(gdn, nullptr);
    EXPECT_FALSE(gdn->get_fuse_qk_l2norm());
    EXPECT_GT(gdn->get_q_l2_norm_eps(), 0.f);
    EXPECT_GT(gdn->get_k_l2_norm_eps(), 0.f);
    const bool joined = layout == QkSlices::Adjacent || layout == QkSlices::Offset;
    EXPECT_EQ(ov::is_type<v1::Split>(gdn->get_input_node_shared_ptr(0)), joined);
    if (joined) {
        EXPECT_EQ(gdn->get_input_node_shared_ptr(0), gdn->get_input_node_shared_ptr(1));
        EXPECT_EQ(gdn->input_value(0).get_index(), 0u);
        EXPECT_EQ(gdn->input_value(1).get_index(), 1u);
    }
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{gdn->input_value(0), gdn->input_value(1), q}, parameters);
    const auto reference = std::make_shared<ov::Model>(
        ov::OutputVector{ov::frontend::gguf::make_l2_norm(q, eps), ov::frontend::gguf::make_l2_norm(k, eps), q},
        parameters);
    ov::Core core;
    auto compiled = core.compile_model(model, "CPU", ov::hint::inference_precision(ov::element::f32));
    auto compiled_ref = core.compile_model(reference, "CPU", ov::hint::inference_precision(ov::element::f32));
    for (const size_t tokens : {1u, 3u}) {
        const ov::Shape input_shape{batch, 1, tokens, features};
        std::vector<float> data(ov::shape_size(input_shape));
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = i % 12 < 4 ? 0.f : (i % 12 < 8 ? 1e-8f : 0.25f * static_cast<float>(i % 7) - 0.5f);
        auto request = compiled.create_infer_request();
        auto ref_request = compiled_ref.create_infer_request();
        for (size_t i = 0; i < parameters.size(); ++i) {
            const auto tensor = ov_gguf_test::make_f32_tensor(input_shape, data);
            request.set_input_tensor(i, tensor);
            ref_request.set_input_tensor(i, tensor);
        }
        request.infer();
        ref_request.infer();
        for (size_t i = 0; i < 3; ++i) {
            const auto expected = ref_request.get_output_tensor(i);
            EXPECT_EQ(request.get_output_tensor(i).get_shape(), expected.get_shape());
            ov_gguf_test::expect_near(
                request.get_output_tensor(i),
                {expected.data<const float>(), expected.data<const float>() + expected.get_size()},
                1e-6f);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(GGUFOps,
                         GGUFQkNormalization,
                         testing::Values(QkSlices::Adjacent,
                                         QkSlices::Offset,
                                         QkSlices::Gap,
                                         QkSlices::Strided,
                                         QkSlices::SeparateSources,
                                         QkSlices::ExplicitShape));

TEST(GGUFOps, GatedDeltaNetFusesQkNormWithSquaredEps) {
    const ov::PartialShape qkv_shape{1, -1, 2, 4}, gate_shape{1, -1, 2, 1};
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_GATED_DELTA_NET",
        std::vector<ov_gguf_test::TensorDesc>{{"q", ov::element::f32, qkv_shape},
                                              {"k", ov::element::f32, qkv_shape},
                                              {"v", ov::element::f32, qkv_shape},
                                              {"g", ov::element::f32, gate_shape},
                                              {"beta", ov::element::f32, gate_shape},
                                              {"state", ov::element::f32, {1, 2, 4, 4}}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"out", ov::element::f32, qkv_shape},
        std::map<std::string, ov::Any>{{"split_outputs", true}, {"fuse_qk_l2norm", true}, {"qk_l2_norm_eps", 1e-6f}});
    auto values = std::make_shared<ov::frontend::gguf::TensorMap>();
    for (const auto& entry : decoder->get_model_inputs())
        values->emplace(entry.first, entry.second);
    const ov::frontend::gguf::NodeContext context(decoder, values);
    const auto outputs = ov::frontend::gguf::op::translate_gated_delta_net(context);
    const auto gdn = ov::as_type_ptr<internal::GatedDeltaNet>(outputs[0].get_node_shared_ptr());
    ASSERT_NE(gdn, nullptr);
    EXPECT_TRUE(gdn->get_fuse_qk_l2norm());
    EXPECT_FLOAT_EQ(gdn->get_q_l2_norm_eps(), 1e-12f);
    EXPECT_FLOAT_EQ(gdn->get_k_l2_norm_eps(), 1e-12f);
    EXPECT_EQ(gdn->input_value(0), values->at("q"));
    EXPECT_EQ(gdn->input_value(1), values->at("k"));
}

TEST(GGUFOps, GatedDeltaNetSplitOutputsIRRoundTrip) {
    using namespace ov_gguf_test;
    const auto f32 = ov::element::f32;
    const ov::PartialShape vectors{1, -1, 1, 2};
    const ov::PartialShape scalars{1, -1, 1, 1};
    const auto builder = SingleOpBuilder()
                             .op("GGML_OP_GATED_DELTA_NET")
                             .input("q", f32, vectors)
                             .input("k", f32, vectors)
                             .input("v", f32, vectors)
                             .input("g", f32, scalars)
                             .input("beta", f32, scalars)
                             .input("state", f32, {1, 1, 2, 2})
                             .attr<bool>("split_outputs", true)
                             .output("attention", f32, vectors)
                             .extra_output("new_state");
    const auto fused = builder.build();
    EXPECT_TRUE(ov::is_type<internal::GatedDeltaNet>(fused->output(0).get_node()->input_value(0).get_node()));

    const auto model = builder.build_with_extensions({ov::frontend::gguf::make_gated_delta_net_decomposition()});
    const auto loaded = reload_ir_model(model);
    for (const auto& node : loaded->get_ops())
        EXPECT_FALSE(ov::is_type<internal::GatedDeltaNet>(node));
    ASSERT_EQ(loaded->outputs().size(), 2u);

    // Distinct rows and columns detect a missing transpose on either side of the scan.
    const ov::Shape seq{1, 2, 1, 2}, gate{1, 2, 1, 1}, state{1, 1, 2, 2};
    const std::map<std::string, ov::Tensor> data{{"q", make_f32_tensor(seq, {0, 1, 1, 0})},
                                                 {"k", make_f32_tensor(seq, {1, 0, 0, 1})},
                                                 {"v", make_f32_tensor(seq, {5, 8, 7, 9})},
                                                 {"g", make_f32_tensor(gate, {0, 0})},
                                                 {"beta", make_f32_tensor(gate, {0.5f, 1})},
                                                 {"state", make_f32_tensor(state, {1, 2, 3, 4})}};
    ov::TensorVector inputs;
    for (const auto& input : loaded->inputs())
        inputs.push_back(data.at(input.get_any_name()));
    ov::TensorVector outputs{ov::Tensor(f32, seq), ov::Tensor(f32, state)};
    ASSERT_TRUE(loaded->evaluate(outputs, inputs));
    EXPECT_EQ(outputs[0].get_shape(), seq);
    EXPECT_EQ(outputs[1].get_shape(), state);
    const float scale = 1.f / std::sqrt(2.f);
    expect_near(outputs[0], {3 * scale, 4 * scale, 3 * scale, 5 * scale});
    expect_near(outputs[1], {3, 5, 7, 9});
}

TEST(GGUFOps, GatedDeltaNetF16SplitIRRoundTrip) {
    using namespace ov_gguf_test;
    const auto f16 = ov::element::f16;
    const ov::Shape seq{1, 1, 1, 2}, scalar{1, 1, 1, 1}, state{1, 1, 2, 2};
    for (const auto state_type : {f16, ov::element::f32}) {
        SCOPED_TRACE(state_type.get_type_name());
        const auto builder = SingleOpBuilder()
                                 .op("GGML_OP_GATED_DELTA_NET")
                                 .input("q", f16, seq)
                                 .input("k", f16, seq)
                                 .input("v", f16, seq)
                                 .input("g", f16, scalar)
                                 .input("beta", f16, scalar)
                                 .input("state", state_type, state)
                                 .attr<bool>("split_outputs", true)
                                 .output("attention", f16, seq)
                                 .extra_output("new_state");
        const auto fused = builder.build();
        const auto model = builder.build_with_extensions({ov::frontend::gguf::make_gated_delta_net_decomposition()});
        const auto loaded = reload_ir_model(model);
        ASSERT_EQ(loaded->outputs().size(), 2u);
        EXPECT_EQ(loaded->get_output_element_type(0), fused->get_output_element_type(0));
        EXPECT_EQ(loaded->get_output_element_type(1), fused->get_output_element_type(1));

        // The untouched row detects accidental narrowing of an f32 state to the query precision.
        const float preserved = state_type == f16 ? 3.f : 3.000244140625f;
        const auto make_state = state_type == f16 ? make_f16_tensor : make_f32_tensor;
        const std::map<std::string, ov::Tensor> data{{"q", make_f16_tensor(seq, {1, 0})},
                                                     {"k", make_f16_tensor(seq, {1, 0})},
                                                     {"v", make_f16_tensor(seq, {5, 8})},
                                                     {"g", make_f16_tensor(scalar, {0})},
                                                     {"beta", make_f16_tensor(scalar, {0.5f})},
                                                     {"state", make_state(state, {1, 2, preserved, 4})}};
        ov::TensorVector inputs;
        for (const auto& input : loaded->inputs())
            inputs.push_back(data.at(input.get_any_name()));
        ov::TensorVector outputs{ov::Tensor(f16, seq), ov::Tensor(state_type, state)};
        ASSERT_TRUE(loaded->evaluate(outputs, inputs));
        ASSERT_EQ(outputs[0].get_shape(), seq);
        const auto* attention = outputs[0].data<const ov::float16>();
        EXPECT_EQ(attention[0], ov::float16(3.f / std::sqrt(2.f)));
        EXPECT_EQ(attention[1], ov::float16(5.f / std::sqrt(2.f)));
        ASSERT_EQ(outputs[1].get_shape(), state);
        const std::vector<float> expected{3, 5, preserved, 4};
        for (size_t i = 0; i < expected.size(); ++i) {
            const float actual = state_type == f16 ? static_cast<float>(outputs[1].data<const ov::float16>()[i])
                                                   : outputs[1].data<const float>()[i];
            EXPECT_EQ(actual, expected[i]) << "state index " << i;
        }
    }
}

TEST(GGUFOps, GatedDeltaNetPackedIRRoundTrip) {
    using namespace ov_gguf_test;
    const auto f32 = ov::element::f32;
    const auto model = SingleOpBuilder()
                           .op("GGML_OP_GATED_DELTA_NET")
                           .input("q", f32, {1, 1, 1, 2})
                           .input("k", f32, {1, 1, 1, 2})
                           .input("v", f32, {1, 1, 1, 2})
                           .input("g", f32, {1, 1, 1, 1})
                           .input("beta", f32, {1, 1, 1, 1})
                           .input("state", f32, {1, 1, 2, 2})
                           .output("out", f32, {1, 1, 3, 2})
                           .build_with_extensions({ov::frontend::gguf::make_gated_delta_net_decomposition()});
    const auto loaded = reload_ir_model(model);
    const ov::Shape seq{1, 1, 1, 2}, gate{1, 1, 1, 1};
    const std::map<std::string, ov::Tensor> data{{"q", make_f32_tensor(seq, {0, 1})},
                                                 {"k", make_f32_tensor(seq, {1, 0})},
                                                 {"v", make_f32_tensor(seq, {5, 8})},
                                                 {"g", make_f32_tensor(gate, {0})},
                                                 {"beta", make_f32_tensor(gate, {0.5f})},
                                                 {"state", make_f32_tensor({1, 1, 2, 2}, {1, 3, 2, 4})}};
    ov::TensorVector inputs;
    for (const auto& input : loaded->inputs())
        inputs.push_back(data.at(input.get_any_name()));
    ov::TensorVector outputs{ov::Tensor(f32, {1, 1, 3, 2})};
    ASSERT_TRUE(loaded->evaluate(outputs, inputs));
    const float scale = 1.f / std::sqrt(2.f);
    expect_near(outputs[0], {3 * scale, 4 * scale, 3, 3, 5, 4});
}

}  // namespace
