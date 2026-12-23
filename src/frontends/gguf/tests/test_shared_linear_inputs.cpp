// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <tuple>
#include <utility>
#include <vector>

#include "builder/blocks/common.hpp"
#include "builder/blocks/ffn.hpp"
#include "gtest/gtest.h"
#include "node_context.hpp"
#include "op_table.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/transpose.hpp"
#include "pass/materialize_weights.hpp"
#include "quant/weights.hpp"
#include "utils.hpp"

namespace {
using namespace ov::frontend::gguf;

ov::Output<ov::Node> projection(std::shared_ptr<TensorMap>& tensors,
                                const std::shared_ptr<ConstantCache>& cache,
                                const ov::PartialShape& shape,
                                size_t width,
                                const std::map<std::string, ov::Any>& attributes = {}) {
    const std::string weight_name = "w" + std::to_string(width);
    std::vector<float> values(width * 8);
    for (size_t i = 0; i < values.size(); ++i)
        values[i] = (static_cast<int>(i % 7) - 3) / 8.f;
    (*tensors)[weight_name] = ov::op::v0::Constant::create(ov::element::f32, {width, 8}, values);
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_MUL_MAT",
        std::vector<ov_gguf_test::TensorDesc>{{weight_name, ov::element::f32, {1, 1, static_cast<int64_t>(width), 8}},
                                              {"x", tensors->at("x").get_element_type(), shape}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"y", ov::element::f32, ov::PartialShape::dynamic()},
        attributes);
    return op::translate_mulmat(NodeContext(decoder, tensors, cache))[0];
}

std::shared_ptr<ov::Node> linear_node(const ov::Output<ov::Node>& output) {
    auto node = output.get_node_shared_ptr();
    if (node->get_type_name() == std::string("Unsqueeze") || node->get_type_name() == std::string("Reshape"))
        node = node->get_input_node_shared_ptr(0);
    return node;
}

DecoderConfig geglu_config(int width, const GgufWeightTable& weights) {
    DecoderParameters parameters;
    parameters.dimensions.layers = 1;
    parameters.dimensions.embedding = width;
    parameters.dimensions.query_heads = 1;
    parameters.dimensions.kv_heads = 1;
    parameters.dimensions.head_size = width;
    parameters.normalization.epsilon = 1e-5f;
    parameters.activation = FfnActivation::GeGlu;
    return DecoderConfig(parameters, weights);
}
}  // namespace

TEST(GGUFSharedLinearInputs, PreservesBatchesDynamicShapesAndEmptyTokens) {
    const ov::PartialShape shape{2, 1, -1, -1};
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto tensors = std::make_shared<TensorMap>(TensorMap{{"x", x}});
    const auto y = projection(tensors, std::make_shared<ConstantCache>(), shape, 3);
    ASSERT_EQ(y.get_partial_shape(), (ov::PartialShape{2, 1, -1, 3}));
    ASSERT_EQ(y.get_node()->get_type_name(), std::string("MatMul"));
    const auto mm = linear_node(y);
    ASSERT_EQ(mm->input_value(0), x->output(0));
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
    for (size_t tokens : {0, 1, 3}) {
        ov::Tensor input(ov::element::f32, {2, 1, tokens, 8});
        for (size_t i = 0; i < input.get_size(); ++i)
            input.data<float>()[i] = (static_cast<int>(i % 11) - 5) / 4.f;
        ov::Tensor output(ov::element::f32, {2, 1, tokens, 3});
        ov::TensorVector outputs{output};
        ASSERT_TRUE(model->evaluate(outputs, {input}));
        ASSERT_EQ(outputs[0].get_shape(), (ov::Shape{2, 1, tokens, 3}));
        for (size_t row = 0; row < 2 * tokens; ++row) {
            for (size_t n = 0; n < 3; ++n) {
                float expected = 0;
                for (size_t k = 0; k < 8; ++k)
                    expected += input.data<float>()[row * 8 + k] * (static_cast<int>((n * 8 + k) % 7) - 3) / 8.f;
                EXPECT_FLOAT_EQ(outputs[0].data<float>()[row * 3 + n], expected);
            }
        }
    }
}

TEST(GGUFSharedLinearInputs, SharesRotationAndTrailingConversionAcrossProjections) {
    const ov::PartialShape shape{2, 1, -1, 8};
    for (const auto type : {ov::element::f32, ov::element::f16}) {
        const auto x = std::make_shared<ov::op::v0::Parameter>(type, shape);
        auto tensors = std::make_shared<TensorMap>(TensorMap{{"x", x}});
        const auto cache = std::make_shared<ConstantCache>();
        const std::map<std::string, ov::Any> attributes{{"hadamard_block", int64_t{8}}};
        const auto q = projection(tensors, cache, shape, 3, attributes);
        const auto k = projection(tensors, cache, shape, 5, attributes);
        auto gate_attributes = attributes;
        gate_attributes["activation_rank"] = 3;
        const auto gate = projection(tensors, cache, shape, 7, gate_attributes);
        const auto shared_input = linear_node(q)->input_value(0);
        EXPECT_EQ(shared_input, linear_node(k)->input_value(0));
        EXPECT_NE(shared_input, linear_node(gate)->input_value(0));
        EXPECT_EQ(gate.get_partial_shape(), (ov::PartialShape{2, -1, 7}));
        EXPECT_EQ(cache->hadamard_outputs.size(), 1);
        EXPECT_EQ(cache->f32_activations.size(), type == ov::element::f16 ? 2 : 0);
        EXPECT_EQ(cache->rank3_activations.size(), 1);
        auto rotation = shared_input.get_node_shared_ptr();
        if (type == ov::element::f16)
            rotation = rotation->get_input_node_shared_ptr(0);
        EXPECT_EQ(rotation->get_type_name(), std::string("Reshape"));
    }
}

TEST(GGUFSharedLinearInputs, LeavesBroadcastWeightLayoutsUnchanged) {
    for (const auto& shape : {ov::PartialShape{2, 2, -1, 8}, ov::PartialShape{2, -1, -1, 8}}) {
        const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto tensors = std::make_shared<TensorMap>(TensorMap{{"x", x}});
        const auto cache = std::make_shared<ConstantCache>();
        const auto y = projection(tensors, cache, shape, 3, {{"hadamard_block", int64_t{8}}});
        EXPECT_EQ(linear_node(y)->get_input_partial_shape(0), shape);
        EXPECT_TRUE(cache->f32_activations.empty());
    }
    const ov::PartialShape shape{2, 1, -1, 8};
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto tensors = std::make_shared<TensorMap>(TensorMap{{"x", x}});
    const auto cache = std::make_shared<ConstantCache>();
    (*tensors)["w"] = ov::op::v0::Constant::create(ov::element::f32, {2, 3, 8}, {1.f});
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_MUL_MAT",
        std::vector<ov_gguf_test::TensorDesc>{{"w", ov::element::f32, {1, 2, 3, 8}}, {"x", ov::element::f32, shape}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"y", ov::element::f32, ov::PartialShape::dynamic()},
        std::map<std::string, ov::Any>{{"hadamard_block", int64_t{8}}});
    const auto y = op::translate_mulmat(NodeContext(decoder, tensors, cache))[0];
    EXPECT_EQ(linear_node(y)->get_input_partial_shape(0), shape);
    EXPECT_EQ(y.get_partial_shape(), (ov::PartialShape{2, 2, -1, 3}));
    EXPECT_TRUE(cache->f32_activations.empty());
}

TEST(GGUFSharedLinearInputs, TernaryProjectionsExposeSupportedHadamardMatrices) {
    for (const int64_t block : {256, 512, 1024, 4096}) {
        SCOPED_TRACE(block);
        const ov::PartialShape shape{2, 1, -1, block};
        const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        const auto w = ov::op::v0::Constant::create(ov::element::u2, {16, static_cast<size_t>(block)}, {1});
        auto tensors = std::make_shared<TensorMap>(
            TensorMap{{"x", x}, {"w", std::make_shared<ov::op::v0::Convert>(w, ov::element::f32)}});
        const auto cache = std::make_shared<ConstantCache>();
        const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
            "GGML_OP_MUL_MAT",
            std::vector<ov_gguf_test::TensorDesc>{{"w", ov::element::f32, {1, 1, 16, block}},
                                                  {"x", ov::element::f32, shape}},
            std::vector<ov_gguf_test::TensorDesc>{},
            ov_gguf_test::TensorDesc{"y", ov::element::f32, ov::PartialShape::dynamic()},
            std::map<std::string, ov::Any>{{"hadamard_block", block}});
        const NodeContext context(decoder, tensors, cache);
        const auto first = op::translate_mulmat(context)[0];
        const auto second = op::translate_mulmat(context)[0];
        EXPECT_EQ(first.get_partial_shape(), (ov::PartialShape{2, 1, -1, 16}));
        const auto fc = linear_node(first);
        EXPECT_EQ(fc->get_output_partial_shape(0), (ov::PartialShape{2, -1, 16}));
        EXPECT_EQ(fc->input_value(0), linear_node(second)->input_value(0));
        const auto rotation = fc->get_input_node_shared_ptr(0)->get_input_node_shared_ptr(0);
        ASSERT_EQ(rotation->get_type_name(), std::string("MatMul"));
        const auto matrix = ov::as_type_ptr<ov::op::v0::Constant>(rotation->get_input_node_shared_ptr(1));
        ASSERT_NE(matrix, nullptr);
        EXPECT_EQ(matrix->get_shape(), (ov::Shape{static_cast<size_t>(block), static_cast<size_t>(block)}));
        EXPECT_EQ(matrix, context.get_hadamard_matrix(ov::element::f32, block));
        EXPECT_EQ(cache->hadamard_matrices.size(), 1);
        EXPECT_EQ(cache->hadamard_outputs.size(), 1);
    }
}

TEST(GGUFSharedLinearInputs, TernaryProjectionRestoresSelectedTokenBatchLayout) {
    const ov::PartialShape shape{1, 1, -1, 8};
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto w = ov::op::v0::Constant::create(ov::element::u2, {3, 8}, {1});
    auto tensors = std::make_shared<TensorMap>(
        TensorMap{{"x", x}, {"w", std::make_shared<ov::op::v0::Convert>(w, ov::element::f32)}});
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_MUL_MAT",
        std::vector<ov_gguf_test::TensorDesc>{{"w", ov::element::f32, {1, 1, 3, 8}}, {"x", ov::element::f32, shape}},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"y", ov::element::f32, ov::PartialShape::dynamic()},
        std::map<std::string, ov::Any>{});
    const auto y = op::translate_mulmat(NodeContext(decoder, tensors, std::make_shared<ConstantCache>()))[0];
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
    x->set_partial_shape({1, -1, 1, 8});
    model->validate_nodes_and_infer_types();
    EXPECT_EQ(model->output().get_partial_shape(), (ov::PartialShape{1, -1, 1, 3}));
    ov::Tensor input(ov::element::f32, {1, 5, 1, 8});
    for (size_t i = 0; i < input.get_size(); ++i)
        input.data<float>()[i] = static_cast<float>(i);
    ov::TensorVector outputs{ov::Tensor(ov::element::f32, {1, 5, 1, 3})};
    ASSERT_TRUE(model->evaluate(outputs, {input}));
    EXPECT_EQ(outputs[0].get_shape(), (ov::Shape{1, 5, 1, 3}));
    for (size_t row = 0; row < 5; ++row)
        for (size_t column = 0; column < 3; ++column)
            EXPECT_FLOAT_EQ(outputs[0].data<float>()[row * 3 + column], 64.f * row + 28.f);
}

TEST(GGUFHadamardSharing, InverseRotationUsesSupportedMatrix) {
    using namespace ov::frontend::gguf;
    constexpr int64_t block = 256;
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, block});
    auto tensors = std::make_shared<TensorMap>(TensorMap{{"x", x}});
    const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
        "GGML_OP_GET_ROWS",
        std::vector<ov_gguf_test::TensorDesc>{},
        std::vector<ov_gguf_test::TensorDesc>{},
        ov_gguf_test::TensorDesc{"y", ov::element::f32, ov::PartialShape::dynamic()},
        std::map<std::string, ov::Any>{{"hadamard_block", block}, {"hadamard_inverse", true}});
    const auto y = apply_hadamard(NodeContext(decoder, tensors, std::make_shared<ConstantCache>()), x);
    ASSERT_EQ(y.get_node()->get_type_name(), std::string("Reshape"));
    EXPECT_EQ(y.get_node()->get_input_node_shared_ptr(0)->get_type_name(), std::string("MatMul"));
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{y}, ov::ParameterVector{x});
    for (const bool decomposed : {false, true}) {
        if (decomposed) {
            decompose_hadamard(y);
            model->validate_nodes_and_infer_types();
        }
        for (const size_t tokens : {1, 3}) {
            ov::Tensor input(ov::element::f32, {2, tokens, block});
            std::fill_n(input.data<float>(), input.get_size(), 1.f);
            ov::TensorVector output{ov::Tensor(ov::element::f32, {2, tokens, block})};
            ASSERT_TRUE(model->evaluate(output, {input}));
            for (size_t i = 0; i < input.get_size(); ++i)
                EXPECT_FLOAT_EQ(output[0].data<float>()[i], i % block == 0 ? 16.f : 0.f);
        }
    }
}

TEST(GGUFHadamardSharing, DistinguishesSignsDirectionLayoutAndConversionScope) {
    const ov::PartialShape shape{2, -1, 8};
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    auto tensors = std::make_shared<TensorMap>(TensorMap{{"x", x}});
    const auto cache = std::make_shared<ConstantCache>();
    const auto rotate = [&](const ov::Tensor& signs,
                            bool inverse,
                            const std::vector<int64_t>& heads,
                            const std::shared_ptr<ConstantCache>& conversion_cache) {
        const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
            "GGML_OP_MUL_MAT",
            std::vector<ov_gguf_test::TensorDesc>{{"x", ov::element::f32, shape}},
            std::vector<ov_gguf_test::TensorDesc>{},
            ov_gguf_test::TensorDesc{"y", ov::element::f32, shape},
            std::map<std::string, ov::Any>{{"hadamard_block", int64_t{8}},
                                           {"hadamard_signs", signs},
                                           {"hadamard_inverse", inverse},
                                           {"hadamard_gdn_heads", heads}});
        return apply_hadamard(NodeContext(decoder, tensors, conversion_cache), x);
    };
    ov::Tensor signs(ov::element::f32, {8});
    std::fill_n(signs.data<float>(), 8, 1.f);
    const auto first = rotate(signs, false, {}, cache);
    ov::Tensor same(ov::element::f32, {8});
    std::copy_n(signs.data<float>(), 8, same.data<float>());
    EXPECT_EQ(first, rotate(same, false, {}, cache));
    same.data<float>()[3] = -1.f;
    EXPECT_NE(first, rotate(same, false, {}, cache));
    EXPECT_NE(first, rotate(signs, true, {}, cache));
    EXPECT_NE(first, rotate(signs, false, {2, 2, 2}, cache));
    EXPECT_NE(first, rotate(signs, false, {}, std::make_shared<ConstantCache>()));
}

TEST(GGUFSharedLinearInputs, JointInterleavedProjectionPreservesHeadsBatchesAndTokens) {
    using namespace ov::frontend::gguf;
    for (const auto& shape : {ov::PartialShape{2, -1, 8}, ov::PartialShape{2, 1, -1, 8}}) {
        GgufWeightTable weights;
        GraphEmitter emitter(weights, "test");
        const auto x = emitter.add_input("x", ov::element::f32, shape);
        weights["joint.weight"] = ov::Tensor(ov::element::f32, {12, 8});
        for (size_t i = 0; i < 96; ++i)
            weights["joint.weight"].data.data<float>()[i] = (static_cast<int>(i % 13) - 6) / 8.f;
        emitter.add_weight("joint.weight");
        const auto joint = emitter.add_op("GGML_OP_MUL_MAT", "joint", {"joint.weight", "x"});
        const auto parts = blocks::split_interleaved_projection(emitter, joint, {"q", "gate"}, 3, 2);
        const auto model =
            std::make_shared<ov::Model>(ov::OutputVector{emitter.value(parts[0]), emitter.value(parts[1])},
                                        ov::ParameterVector{x});
        ASSERT_TRUE(pass::MaterializeGGUFWeights().run_on_model(model));
        for (const size_t tokens : {1, 3}) {
            auto input_shape = shape.get_max_shape();
            input_shape[input_shape.size() - 2] = tokens;
            ov::Tensor input(ov::element::f32, input_shape);
            for (size_t i = 0; i < input.get_size(); ++i)
                input.data<float>()[i] = (static_cast<int>(i % 11) - 5) / 4.f;
            auto output_shape = input_shape;
            output_shape.back() = 6;
            ov::TensorVector outputs{ov::Tensor(ov::element::f32, output_shape),
                                     ov::Tensor(ov::element::f32, output_shape)};
            ASSERT_TRUE(model->evaluate(outputs, {input}));
            for (size_t part = 0; part < 2; ++part) {
                ASSERT_EQ(outputs[part].get_shape(), output_shape);
                for (size_t row = 0; row < 2 * tokens; ++row) {
                    for (size_t n = 0; n < 6; ++n) {
                        const size_t weight_row = (n / 2) * 4 + part * 2 + n % 2;
                        float expected = 0;
                        for (size_t k = 0; k < 8; ++k)
                            expected += input.data<float>()[row * 8 + k] *
                                        weights["joint.weight"].data.data<float>()[weight_row * 8 + k];
                        EXPECT_FLOAT_EQ(outputs[part].data<float>()[row * 6 + n], expected);
                    }
                }
            }
        }
    }
}

TEST(GGUFSharedLinearInputs, GateUpProjectionKeepsGLUBranchesRank3) {
    using namespace ov::frontend::gguf;
    GgufWeightTable weights;
    GraphEmitter emitter(weights, "test");
    const auto x = emitter.add_input("x", ov::element::f32, {2, 1, -1, 8});
    for (const auto* name : {"ffn_gate.weight", "ffn_up.weight"}) {
        weights[name] = ov::Tensor(ov::element::f32, {3, 8});
        for (size_t i = 0; i < 24; ++i)
            weights[name].data.data<float>()[i] = (static_cast<int>(i % 7) - 3) / 8.f;
    }
    const auto output = blocks::swiglu_gate_up(emitter,
                                               "ffn_gate.weight",
                                               "ffn_up.weight",
                                               "x",
                                               "ffn_gate",
                                               "ffn_up",
                                               "ffn_swiglu",
                                               false);
    EXPECT_EQ(emitter.value("ffn_gate").get_partial_shape(), (ov::PartialShape{2, -1, 3}));
    EXPECT_EQ(emitter.value("ffn_up").get_partial_shape(), (ov::PartialShape{2, -1, 3}));
    EXPECT_EQ(emitter.value("ffn_swiglu").get_partial_shape(), (ov::PartialShape{2, -1, 3}));
    EXPECT_EQ(emitter.value(output).get_partial_shape(), (ov::PartialShape{2, 1, -1, 3}));
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{emitter.value(output)}, ov::ParameterVector{x});
    ASSERT_TRUE(pass::MaterializeGGUFWeights().run_on_model(model));
    for (const size_t tokens : {1, 3}) {
        ov::Tensor input(ov::element::f32, {2, 1, tokens, 8});
        for (size_t i = 0; i < input.get_size(); ++i)
            input.data<float>()[i] = (static_cast<int>(i % 11) - 5) / 4.f;
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, {2, 1, tokens, 3})};
        ASSERT_TRUE(model->evaluate(outputs, {input}));
        for (size_t row = 0; row < 2 * tokens; ++row) {
            for (size_t n = 0; n < 3; ++n) {
                float projection = 0;
                for (size_t k = 0; k < 8; ++k)
                    projection +=
                        input.data<float>()[row * 8 + k] * weights["ffn_gate.weight"].data.data<float>()[n * 8 + k];
                EXPECT_NEAR(outputs[0].data<float>()[row * 3 + n],
                            projection * projection / (1 + std::exp(-projection)),
                            1e-6f);
            }
        }
    }
}

TEST(GGUFSharedLinearInputs, SwiGLUQ4KProjectionsRemainRankThree) {
    GgufWeightTable weights;
    GraphEmitter emitter(weights, "test");
    emitter.add_input("x", ov::element::f32, {2, 1, -1, 256});
    for (const auto* name : {"ffn_gate.weight", "ffn_up.weight"}) {
        auto& weight = weights[name];
        weight.shape = {3, 256};
        weight.qtype = GGUF_TYPE_Q4_K;
        weight.source_name = name;
        weight.data = ov::Tensor(ov::element::u8, {3 * 144});
        std::fill_n(weight.data.data<uint8_t>(), weight.data.get_size(), 0);
    }
    const auto output = blocks::swiglu_gate_up(emitter,
                                               "ffn_gate.weight",
                                               "ffn_up.weight",
                                               "x",
                                               "ffn_gate",
                                               "ffn_up",
                                               "ffn_swiglu",
                                               false);
    for (const auto* name : {"ffn_gate", "ffn_up", "ffn_swiglu"})
        EXPECT_EQ(emitter.value(name).get_partial_shape(), (ov::PartialShape{2, -1, 3})) << name;
    EXPECT_EQ(emitter.value(output).get_partial_shape(), (ov::PartialShape{2, 1, -1, 3}));
}

TEST(GGUFSharedLinearInputs, GeGLUKeepsDenseProjectionsRankThree) {
    GgufWeightTable weights;
    GraphEmitter emitter(weights, "test");
    const auto x = emitter.add_input("x", ov::element::f32, {2, 1, -1, 8});
    for (const auto* name : {"ffn_gate.weight", "ffn_up.weight"}) {
        weights[name] = ov::Tensor(ov::element::f32, {3, 8});
        for (size_t i = 0; i < 24; ++i)
            weights[name].data.data<float>()[i] = (static_cast<int>(i % 7) - 3) / 8.f;
    }
    weights["ffn_down.weight"] = ov::Tensor(ov::element::f32, {8, 3});
    blocks::geglu_ffn(emitter, geglu_config(8, weights), "", "x");
    for (const auto* name : {"ffn_gate", "ffn_up", "ffn_geglu"}) {
        EXPECT_EQ(emitter.value(name).get_partial_shape(), (ov::PartialShape{2, -1, 3})) << name;
    }
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{emitter.value("ffn_geglu")}, ov::ParameterVector{x});
    ASSERT_TRUE(pass::MaterializeGGUFWeights().run_on_model(model));
    for (const size_t tokens : {1, 3}) {
        ov::Tensor input(ov::element::f32, {2, 1, tokens, 8});
        for (size_t i = 0; i < input.get_size(); ++i)
            input.data<float>()[i] = (static_cast<int>(i % 11) - 5) / 4.f;
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, {2, tokens, 3})};
        ASSERT_TRUE(model->evaluate(outputs, {input}));
        EXPECT_EQ(outputs[0].get_shape(), (ov::Shape{2, tokens, 3}));
        for (size_t row = 0; row < 2 * tokens; ++row) {
            for (size_t n = 0; n < 3; ++n) {
                float projection = 0;
                for (size_t k = 0; k < 8; ++k)
                    projection +=
                        input.data<float>()[row * 8 + k] * weights["ffn_gate.weight"].data.data<float>()[n * 8 + k];
                const float gelu =
                    0.5f * projection *
                    (1.f + std::tanh(0.7978845608f * (projection + 0.044715f * projection * projection * projection)));
                EXPECT_NEAR(outputs[0].data<float>()[row * 3 + n], gelu * projection, 1e-6f);
            }
        }
    }
}

TEST(GGUFSharedLinearInputs, GeGLUSelectsProjectionRankForQuantizedWeights) {
    const std::vector<std::tuple<GgufTensorType, GgufTensorType, int>> formats{
        {GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_0, 3},
        {GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_K, 4},
        {GGUF_TYPE_Q4_K, GGUF_TYPE_Q4_0, 4},
        {GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_K, 4},
        {GGUF_TYPE_Q2_0, GGUF_TYPE_Q4_K, 3},
        {GGUF_TYPE_Q4_K, GGUF_TYPE_Q2_K, 3},
        {GGUF_TYPE_PQ2_0, GGUF_TYPE_PQ2_0, 3},
        {GGUF_TYPE_PTQ1_0, GGUF_TYPE_PTQ1_0, 3},
    };
    const auto bytes_per_row = [](GgufTensorType type) {
        switch (type) {
        case GGUF_TYPE_Q2_0:
            return 72;
        case GGUF_TYPE_Q2_K:
            return 84;
        case GGUF_TYPE_PQ2_0:
            return 68;
        case GGUF_TYPE_PTQ1_0:
            return 56;
        case GGUF_TYPE_Q4_K:
        case GGUF_TYPE_Q4_0:
            return 144;
        default:
            OPENVINO_THROW("Unexpected test weight format");
        }
    };
    for (const auto& [gate_type, up_type, rank] : formats) {
        SCOPED_TRACE(static_cast<int>(gate_type));
        SCOPED_TRACE(static_cast<int>(up_type));
        GgufWeightTable weights;
        GraphEmitter emitter(weights, "test");
        emitter.add_input("x", ov::element::f32, {2, 1, -1, 256});
        for (const auto& [name, type] :
             {std::pair{"ffn_gate.weight", gate_type}, std::pair{"ffn_up.weight", up_type}}) {
            auto& weight = weights[name];
            weight.shape = {3, 256};
            weight.qtype = type;
            weight.source_name = name;
            weight.data = ov::Tensor(ov::element::u8, {3 * static_cast<size_t>(bytes_per_row(type))});
            std::fill_n(weight.data.data<uint8_t>(), weight.data.get_size(), 0);
        }
        weights["ffn_down.weight"] = ov::Tensor(ov::element::f32, {256, 3});
        const auto output = blocks::geglu_ffn(emitter, geglu_config(256, weights), "", "x");
        const auto expected = rank == 3 ? ov::PartialShape{2, -1, 3} : ov::PartialShape{2, 1, -1, 3};
        for (const auto* name : {"ffn_gate", "ffn_up", "ffn_geglu"}) {
            EXPECT_EQ(emitter.value(name).get_partial_shape(), expected) << name;
        }
        EXPECT_EQ(emitter.value(output).get_partial_shape(), (ov::PartialShape{2, 1, -1, 256}));
    }
}

TEST(GGUFSharedLinearInputs, GeGLUQ4KRankFourPreservesBatchesAndTokens) {
    GgufWeightTable weights;
    GraphEmitter emitter(weights, "test");
    const auto x = emitter.add_input("x", ov::element::f32, {2, 1, -1, 256});
    for (const auto& [name, code] :
         {std::pair{"ffn_gate.weight", uint8_t{0x11}}, std::pair{"ffn_up.weight", uint8_t{0x23}}}) {
        auto& weight = weights[name];
        weight.shape = {3, 256};
        weight.qtype = GGUF_TYPE_Q4_K;
        weight.source_name = name;
        weight.data = ov::Tensor(ov::element::u8, {3 * 144});
        auto bytes = weight.data.data<uint8_t>();
        std::fill_n(bytes, weight.data.get_size(), 0);
        for (size_t row = 0; row < 3; ++row) {
            auto block = bytes + row * 144;
            block[1] = 0x20;  // 1/128 in little-endian f16
            std::fill_n(block + 4, 12, 0x01);
            std::fill_n(block + 16, 128, code);
        }
    }
    weights["ffn_down.weight"] = ov::Tensor(ov::element::f32, {256, 3});
    const auto output = blocks::geglu_ffn(emitter, geglu_config(256, weights), "", "x");
    EXPECT_EQ(emitter.value("ffn_geglu").get_partial_shape(), (ov::PartialShape{2, 1, -1, 3}));
    EXPECT_EQ(emitter.value(output).get_partial_shape(), (ov::PartialShape{2, 1, -1, 256}));
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{emitter.value("ffn_geglu")}, ov::ParameterVector{x});
    ASSERT_TRUE(pass::MaterializeGGUFWeights().run_on_model(model));
    std::vector<ov::Tensor> dense;
    for (const auto* name : {"ffn_gate.weight", "ffn_up.weight"}) {
        const auto weight_model =
            std::make_shared<ov::Model>(ov::OutputVector{make_weight_node(weights[name])}, ov::ParameterVector{});
        ov::TensorVector output{ov::Tensor(ov::element::f32, {3, 256})};
        ASSERT_TRUE(weight_model->evaluate(output, {}));
        ASSERT_TRUE(std::any_of(output[0].data<const float>(),
                                output[0].data<const float>() + output[0].get_size(),
                                [](float value) {
                                    return value != 0.f;
                                }));
        dense.push_back(output[0]);
    }
    for (const size_t tokens : {1, 3}) {
        ov::Tensor input(ov::element::f32, {2, 1, tokens, 256});
        for (size_t i = 0; i < input.get_size(); ++i)
            input.data<float>()[i] = (static_cast<int>(i % 11) - 5) / 4.f;
        ov::TensorVector outputs{ov::Tensor(ov::element::f32, {2, 1, tokens, 3})};
        ASSERT_TRUE(model->evaluate(outputs, {input}));
        EXPECT_EQ(outputs[0].get_shape(), (ov::Shape{2, 1, tokens, 3}));
        for (size_t row = 0; row < 2 * tokens; ++row) {
            for (size_t column = 0; column < 3; ++column) {
                float gate = 0.f;
                float up = 0.f;
                for (size_t k = 0; k < 256; ++k) {
                    gate += input.data<float>()[row * 256 + k] * dense[0].data<const float>()[column * 256 + k];
                    up += input.data<float>()[row * 256 + k] * dense[1].data<const float>()[column * 256 + k];
                }
                const float gelu =
                    0.5f * gate * (1.f + std::tanh(0.7978845608f * (gate + 0.044715f * gate * gate * gate)));
                EXPECT_NEAR(outputs[0].data<float>()[row * 3 + column], gelu * up, 2e-6f);
            }
        }
    }
}

TEST(GGUFSharedLinearInputs, GroupedProjectionsRespectConvertersAndOutputOrder) {
    const auto check = [](const std::vector<size_t>& widths, auto value) {
        using T = decltype(value);
        SCOPED_TRACE(ov::element::from<T>().get_type_name());
        SCOPED_TRACE(::testing::PrintToString(widths));
        std::vector<std::string> weights, names;
        for (size_t i = 0; i < widths.size(); ++i) {
            names.push_back("projection" + std::to_string(i));
            weights.push_back(names.back() + ".weight");
        }
        GgufWeightTable table;
        auto translators = get_supported_ops();
        size_t calls = 0;
        translators["GGML_OP_MUL_MAT"] = [&](const NodeContext& context) {
            ++calls;
            return op::translate_mulmat(context);
        };
        GraphEmitter emitter(table, "glm5next", &translators);
        const auto x = emitter.add_input("x", ov::element::f32, {2, 1, -1, 8});
        for (size_t i = 0; i < weights.size(); ++i) {
            ov::Tensor data(ov::element::from<T>(), {widths[i], 8});
            for (size_t j = 0; j < data.get_size(); ++j)
                data.data<T>()[j] = T(static_cast<float>(i * 32 + j) / 16.f);
            table[weights[i]] = data;
        }
        blocks::grouped_projections(emitter, weights, "x", names);
        EXPECT_EQ(calls, 1u);
        ov::OutputVector results;
        for (size_t i = 0; i < names.size(); ++i) {
            results.push_back(emitter.value(names[i]));
            const auto ref = emitter.add_op("GGML_OP_MUL_MAT", names[i] + "_ref", {weights[i], "x"});
            results.push_back(emitter.value(ref));
        }
        const auto model = std::make_shared<ov::Model>(results, ov::ParameterVector{x});
        pass::MaterializeGGUFWeights().run_on_model(model);
        for (const size_t tokens : {1, 3, 7}) {
            ov::Tensor input(ov::element::f32, {2, 1, tokens, 8});
            for (size_t i = 0; i < input.get_size(); ++i)
                input.data<float>()[i] = (static_cast<int>(i % 11) - 5) / 4.f;
            ov::TensorVector outputs;
            for (size_t i = 0; i < results.size(); ++i)
                outputs.emplace_back(ov::element::f32, ov::Shape{2, 1, tokens, widths[i / 2]});
            ASSERT_TRUE(model->evaluate(outputs, {input}));
            for (size_t i = 0; i < outputs.size(); i += 2) {
                ASSERT_EQ(outputs[i].get_shape(), outputs[i + 1].get_shape());
                for (size_t j = 0; j < outputs[i].get_size(); ++j)
                    EXPECT_FLOAT_EQ(outputs[i].data<float>()[j], outputs[i + 1].data<float>()[j]);
            }
        }
    };
    check({4, 4, 4}, 0.f);
    check({4, 2, 4}, 0.f);
    check({256, 64}, 0.f);
    check({64, 256}, 0.f);
    check({256, 256, 64}, 0.f);
    check({2, 5, 3}, 0.f);
    check({4}, 0.f);
    check({256, 64}, ov::float16{});
    check({256, 64}, ov::bfloat16{});
}

TEST(GGUFSharedLinearInputs, ProjectionsWithDifferentConvertedTypesStaySeparate) {
    const std::vector<std::string> weights{"a.weight", "b.weight"};
    for (const bool different : {false, true}) {
        SCOPED_TRACE(different);
        GgufWeightTable table;
        for (const auto& name : weights)
            table[name] = ov::Tensor(ov::element::f32, {4, 8});
        auto translators = get_supported_ops();
        const auto convert_weight = translators.at("GGML_OP_NONE");
        translators["GGML_OP_NONE"] = [&](const NodeContext& context) -> ov::OutputVector {
            auto outputs = convert_weight(context);
            if (different && context.get_name() == weights[1])
                outputs[0] = std::make_shared<ov::op::v0::Convert>(outputs[0], ov::element::f16);
            return outputs;
        };
        GraphEmitter emitter(table, "glm5-next", &translators);
        emitter.add_input("x", ov::element::f32, {1, 1, -1, 8});
        blocks::grouped_projections(emitter, weights, "x", {"a", "b"});
        size_t projections = 0;
        for (const auto& node : emitter.graph()->nodes)
            projections += node.op_type == "GGML_OP_MUL_MAT";
        EXPECT_EQ(projections, different ? 2u : 1u);
    }
}

TEST(GGUFSharedLinearInputs, IncompatibleProjectionsUseSeparateConverters) {
    const std::vector<std::string> weights{"a.weight", "b.weight"};
    for (const std::string mode : {"quantized", "mixed", "width", "hadamard"}) {
        SCOPED_TRACE(mode);
        GgufWeightTable table;
        table[weights[0]] = ov::Tensor(ov::element::f32, {4, 256});
        table[weights[1]] =
            ov::Tensor(mode == "mixed" ? ov::element::f16 : ov::element::f32, {4u, mode == "width" ? 128u : 256u});
        if (mode == "quantized") {
            auto& w = table[weights[1]];
            w.qtype = GGUF_TYPE_Q4_K;
            w.source_name = weights[1];
            w.data = ov::Tensor(ov::element::u8, {4 * 144});
            std::fill_n(w.data.data<uint8_t>(), w.data.get_size(), 0);
        }
        GraphEmitter emitter(table, "glm5-next");
        emitter.add_input("x", ov::element::f32, {1, 1, -1, mode == "width" ? -1 : 256});
        if (mode == "hadamard") {
            const auto scalar = [](uint32_t value) {
                ov::Tensor t(ov::element::u32, {1});
                *t.data<uint32_t>() = value;
                return t;
            };
            emitter.configure_hadamard(
                {{"prism.hadamard.version", scalar(1)},
                 {"prism.hadamard.block_size", scalar(8)},
                 {"prism.hadamard.transform", std::string("normalized-sylvester-walsh-hadamard")},
                 {"prism.hadamard.axis", std::string("input-last-dimension")},
                 {"prism.hadamard.sign_mode", std::string("identity")},
                 {"prism.hadamard.weight_names", weights}});
        }
        blocks::grouped_projections(emitter, weights, "x", {"a", "b"});
        emitter.validate_hadamard();
        std::vector<std::string> projected;
        for (const auto& node : emitter.graph()->nodes) {
            if (node.op_type == "GGML_OP_MUL_MAT")
                projected.push_back(node.input_names.front());
        }
        EXPECT_EQ(projected, weights);
    }
}
