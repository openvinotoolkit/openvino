// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <sstream>
#include <tuple>

#include "common_test_utils/common_utils.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "gguf_writer.hpp"
#include "gtest/gtest.h"
#include "helper_ops/gguf_constant.hpp"
#include "node_context.hpp"
#include "op_table.hpp"
#include "op_test_utils.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type_info.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/bitwise_and.hpp"
#include "openvino/op/bitwise_right_shift.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/slice.hpp"
#include "openvino/op/subtract.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/pass/serialize.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/iplugin.hpp"
#include "pass/materialize_weights.hpp"
#include "quant/weights.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"
#include "transformations/utils/gguf_weight_graph.hpp"

namespace {
using namespace ov::frontend::gguf;

ov::TensorVector evaluate(const std::shared_ptr<ov::Model>& model, const ov::TensorVector& inputs = {}) {
    ov::TensorVector outputs;
    for (const auto& output : model->outputs())
        outputs.emplace_back(output.get_element_type(), output.get_shape());
    EXPECT_TRUE(model->evaluate(outputs, inputs));
    return outputs;
}

void normalize(const std::shared_ptr<ov::Model>& model) {
    EXPECT_TRUE(pass::MaterializeGGUFWeights().run_on_model(model));
    EXPECT_EQ(count_ops_of_type<GGUFConstant>(model), 0);
    EXPECT_EQ(count_ops_of_type<ov::op::util::FrameworkNode>(model), 0);
    model->validate_nodes_and_infer_types();
}

void expect_graph(const std::shared_ptr<ov::Model>& model, const std::shared_ptr<ov::Model>& reference) {
    auto comparator = FunctionsComparator::with_default();
    comparator.enable(FunctionsComparator::ATTRIBUTES)
        .enable(FunctionsComparator::CONST_VALUES)
        .enable(FunctionsComparator::CONSUMERS_COUNT);
    const auto comparison = comparator.compare(model->clone(), reference);
    EXPECT_TRUE(comparison.valid) << comparison.message;
}

struct TernarySource {
    GgufWeight source;
    std::vector<float> values;
};

TernarySource ternary(size_t rows, size_t seed, bool code_three = false) {
    constexpr size_t cols = 128;
    TernarySource result;
    result.source.data = ov::Tensor(ov::element::u8, {rows * 36});
    result.source.shape = {rows, cols};
    result.source.qtype = GGUF_TYPE_Q2_0;
    result.source.source_name = "blk.0.attn_" + std::to_string(seed) + ".weight";
    auto* bytes = result.source.data.data<uint8_t>();
    std::memset(bytes, 0, rows * 36);
    for (size_t row = 0; row < rows; ++row) {
        for (size_t group = 0; group < 2; ++group) {
            const ov::float16 scale(static_cast<float>(row + group + seed + 1) * 0.25f);
            const auto bits = scale.to_bits();
            auto* block = bytes + (row * 2 + group) * 18;
            std::memcpy(block, &bits, 2);
            for (size_t col = 0; col < 64; ++col) {
                const uint8_t code = (row * 2 + col + group + seed) % (code_three ? 4 : 3);
                block[2 + col / 4] |= code << (2 * (col % 4));
                result.values.push_back((static_cast<int>(code) - 1) * static_cast<float>(scale));
            }
        }
    }
    return result;
}

void expect_values(const ov::Tensor& output, const std::vector<float>& values) {
    ASSERT_EQ(output.get_element_type(), ov::element::f32);
    ASSERT_EQ(output.get_size(), values.size());
    for (size_t i = 0; i < values.size(); ++i)
        EXPECT_FLOAT_EQ(output.data<const float>()[i], values[i]) << i;
}

std::shared_ptr<ov::Node> row_slice(const ov::Output<ov::Node>& input, int64_t start, int64_t stop, int64_t step = 1) {
    auto constant = [](int64_t value) {
        return ov::op::v0::Constant::create(ov::element::i64, {1}, {value});
    };
    return std::make_shared<ov::op::v8::Slice>(input, constant(start), constant(stop), constant(step), constant(0));
}

TEST(GGUFWeightNormalization, RawMetadataAndClonesRetainSourceStorage) {
    auto source = ternary(2, 0);
    const auto original = std::make_shared<GGUFConstant>(source.source);
    EXPECT_TRUE(ov::is_type<ov::op::util::FrameworkNode>(original));
    auto attrs = original->get_attrs();
    EXPECT_EQ(attrs.get_type_name(), "GGUFConstant");
    EXPECT_EQ(attrs.get_opset_name(), "gguf");
    attrs["diagnostic"] = "raw source";
    original->set_attrs(attrs);
    const auto clone = ov::as_type_ptr<GGUFConstant>(original->clone_with_new_inputs({}));
    ASSERT_TRUE(clone);
    EXPECT_TRUE(ov::is_type<ov::op::util::FrameworkNode>(clone));
    EXPECT_TRUE(clone->get_attrs() == original->get_attrs());
    EXPECT_EQ(clone->source().data.data(), source.source.data.data());
    EXPECT_EQ(clone->source().data.get_byte_size(), 72);
    EXPECT_EQ(clone->get_output_shape(0), (ov::Shape{2, 128}));
    EXPECT_EQ(clone->get_output_element_type(0), ov::element::f32);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{clone}, ov::ParameterVector{});
    source.source = {};
    normalize(model);
    expect_values(evaluate(model)[0], source.values);
    EXPECT_FALSE(pass::MaterializeGGUFWeights().run_on_model(model));
}

TEST(GGUFWeightNormalization, NativeTernaryEmbeddingGathersPackedRowsAfterLowering) {
    using Constant = ov::op::v0::Constant;
    using Convert = ov::op::v0::Convert;
    using Gather = ov::op::v8::Gather;
    using Reshape = ov::op::v1::Reshape;
    auto source = ternary(4, 0);
    auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 2});
    auto gather = std::make_shared<ov::op::v8::Gather>(std::make_shared<GGUFConstant>(source.source),
                                                       indices,
                                                       ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
    auto model = std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{indices});
    ASSERT_TRUE(pass::PreserveGGUFFileWeights().run_on_model(model));
    ASSERT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(model), 1);
    ASSERT_TRUE(ov::pass::ConvertGGUFFileWeights(true).run_on_model(model));
    std::vector<uint8_t> packed(4 * 2 * 16);
    const auto* bytes = source.source.data.data<const uint8_t>();
    for (size_t group = 0; group < 8; ++group)
        std::copy_n(bytes + group * 18 + 2, 16, packed.begin() + group * 16);
    const auto ref_indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 2});
    const auto axis = Constant::create(ov::element::i32, {}, {0});
    const auto selected =
        std::make_shared<Gather>(Constant::create(ov::element::u8, {4, 2, 16}, packed), ref_indices, axis);
    const auto expanded = std::make_shared<Reshape>(std::make_shared<Convert>(selected, ov::element::i32),
                                                    Constant::create(ov::element::i64, {5}, {0, 0, 2, 16, 1}),
                                                    true);
    const auto shifted =
        std::make_shared<ov::op::v15::BitwiseRightShift>(expanded,
                                                         Constant::create(ov::element::i32, {4}, {0, 2, 4, 6}));
    const auto codes = std::make_shared<ov::op::v13::BitwiseAnd>(shifted, Constant::create(ov::element::i32, {}, {3}));
    const auto grouped = std::make_shared<Reshape>(codes, Constant::create(ov::element::i64, {4}, {0, 0, 2, 64}), true);
    const auto signs = std::make_shared<ov::op::v1::Subtract>(
        std::make_shared<Convert>(grouped, ov::element::f16),
        std::make_shared<Convert>(Constant::create(ov::element::u8, {}, {1}), ov::element::f16));
    const auto scales =
        Constant::create(ov::element::f16, {4, 2, 1}, {0.25f, 0.5f, 0.5f, 0.75f, 0.75f, 1.f, 1.f, 1.25f});
    const auto values =
        std::make_shared<ov::op::v1::Multiply>(signs, std::make_shared<Gather>(scales, ref_indices, axis));
    const auto restored = std::make_shared<Reshape>(values, Constant::create(ov::element::i64, {3}, {0, 0, 128}), true);
    expect_graph(model,
                 std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<Convert>(restored, ov::element::f32)},
                                             ov::ParameterVector{ref_indices}));
    bool packed_rows = false;
    for (const auto& node : model->get_ops()) {
        if (ov::is_type<ov::op::v8::Gather>(node) && node->get_input_element_type(0) == ov::element::u8) {
            packed_rows = true;
            EXPECT_TRUE(node->get_input_node_ptr(0)->get_rt_info().count(DecodedGGUFConstant::get_type_info_static()));
        }
    }
    ASSERT_TRUE(packed_rows);
    ov::Tensor ids(ov::element::i32, {1, 2});
    ids.data<int32_t>()[0] = 3;
    ids.data<int32_t>()[1] = 0;
    std::vector<float> expected(source.values.begin() + 3 * 128, source.values.end());
    expected.insert(expected.end(), source.values.begin(), source.values.begin() + 128);
    auto request = ov::Core().compile_model(model, "CPU").create_infer_request();
    request.set_input_tensor(ids);
    request.infer();
    expect_values(request.get_output_tensor(), expected);
}

TEST(GGUFWeightNormalization, QueryRejectsTernaryEmbeddingWhenPackedShiftIsUnsupported) {
    const auto source = ternary(4, 0);
    const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{1, 2});
    const auto gather = std::make_shared<ov::op::v8::Gather>(std::make_shared<GGUFConstant>(source.source),
                                                             indices,
                                                             ov::op::v0::Constant::create(ov::element::i32, {}, {0}));
    gather->set_friendly_name("embedding");
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{indices});
    ASSERT_TRUE(pass::PreserveGGUFFileWeights().run_on_model(model));

    const auto lower = [](std::shared_ptr<ov::Model>& transformed) {
        const auto& indices = transformed->get_parameters().front();
        const auto names = ov::getFusedNamesVector(indices);
        ov::pass::ConvertGGUFFileWeights().run_on_model(transformed);
        EXPECT_EQ(ov::getFusedNamesVector(indices), names);
    };
    EXPECT_EQ(ov::get_supported_nodes(model,
                                      lower,
                                      [](const auto&) {
                                          return true;
                                      })
                  .count("embedding"),
              1);
    size_t rejected_shifts = 0;
    const auto supported = ov::get_supported_nodes(model, lower, [&](const auto& node) {
        if (ov::is_type<ov::op::v15::BitwiseRightShift>(node)) {
            ++rejected_shifts;
            return false;
        }
        return true;
    });
    EXPECT_EQ(rejected_shifts, 1);
    EXPECT_EQ(supported.count("embedding"), 0);
}

TEST(GGUFWeightNormalization, NativeTernaryUpProjectionFoldsSignsAfterLowering) {
    using Constant = ov::op::v0::Constant;
    using Convert = ov::op::v0::Convert;
    using MatMul = ov::op::v0::MatMul;
    using Multiply = ov::op::v1::Multiply;
    auto source = ternary(2, 0);
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 128});
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2});
    auto up = std::make_shared<ov::op::v0::MatMul>(input, std::make_shared<GGUFConstant>(source.source), false, true);
    auto swiglu = std::make_shared<ov::op::v1::Multiply>(up, std::make_shared<ov::op::v4::Swish>(gate));
    auto signs = ov::op::v0::Constant::create(ov::element::f32, {2}, {-1, 1});
    auto multiply = std::make_shared<ov::op::v1::Multiply>(swiglu, signs);
    mark_hadamard_input_sign(*multiply);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{input, gate});
    auto reference = model->clone();
    normalize(reference);
    ASSERT_TRUE(pass::PreserveGGUFFileWeights().run_on_model(model));
    ASSERT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(model), 1);
    std::ostringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const auto payload = bin.str();
    ov::Tensor serialized_weights(ov::element::u8, {payload.size()});
    std::memcpy(serialized_weights.data(), payload.data(), payload.size());
    model = ov::Core().read_model(xml.str(), serialized_weights);
    ASSERT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(model), 1);
    ASSERT_TRUE(has_hadamard_input_sign(model->get_result()->get_input_node_ptr(0)->get_rt_info()));
    ASSERT_TRUE(ov::pass::ConvertGGUFFileWeights().run_on_model(model));
    const std::vector<float> scales{0.25f, 0.5f, 0.5f, 0.75f};
    std::vector<uint8_t> codes(source.values.size());
    for (size_t col = 0; col < codes.size(); ++col)
        codes[col] = static_cast<uint8_t>(1 + source.values[col] / scales[col / 64]);
    const auto shifted = std::make_shared<ov::op::v1::Subtract>(
        std::make_shared<Convert>(Constant::create(ov::element::u2, {2, 2, 64}, codes), ov::element::f16),
        std::make_shared<Convert>(Constant::create(ov::element::u8, {}, {1}), ov::element::f16));
    const auto folded_scales = Constant::create(ov::element::f16, {2, 2, 1}, {-0.25f, -0.5f, 0.5f, 0.75f});
    const auto weights = std::make_shared<ov::op::v1::Reshape>(std::make_shared<Multiply>(shifted, folded_scales),
                                                               Constant::create(ov::element::i64, {2}, {2, 128}),
                                                               false);
    const auto ref_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 128});
    const auto ref_gate = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 2});
    const auto ref_up =
        std::make_shared<MatMul>(ref_input, std::make_shared<Convert>(weights, ov::element::f32), false, true);
    const auto ref_output = std::make_shared<Multiply>(ref_up, std::make_shared<ov::op::v4::Swish>(ref_gate));
    expect_graph(model,
                 std::make_shared<ov::Model>(ov::OutputVector{ref_output}, ov::ParameterVector{ref_input, ref_gate}));
    for (const auto& node : model->get_ops())
        EXPECT_FALSE(has_hadamard_input_sign(node->get_rt_info()));
    ov::Tensor data(ov::element::f32, {1, 128}), gates(ov::element::f32, {1, 2});
    std::fill_n(data.data<float>(), 128, 0.f);
    data.data<float>()[0] = 1.f;
    std::fill_n(gates.data<float>(), 2, 1.f);
    const auto expected = evaluate(reference, {data, gates})[0];
    expect_values(evaluate(model, {data, gates})[0], {expected.data<float>()[0], expected.data<float>()[1]});
}

class GGUFSharedTernaryProjections : public TransformationTestsF, public testing::WithParamInterface<bool> {
protected:
    static constexpr size_t width = 256;
    std::vector<float> expected;

    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::ConvertGGUFFileWeights>();
        comparator.enable(FunctionsComparator::ATTRIBUTES)
            .enable(FunctionsComparator::CONST_VALUES)
            .enable(FunctionsComparator::CONSUMERS_COUNT);
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (HasFailure())
            return;
        ov::Tensor data(ov::element::f32, {1, width});
        std::fill_n(data.data<float>(), width, 0.f);
        data.data<float>()[0] = 1.f;
        const auto values = evaluate(model, {data});
        for (size_t branch = 0; branch < expected.size(); ++branch)
            expect_values(values[branch], {expected[branch]});
    }
};

TEST_P(GGUFSharedTernaryProjections, GroupsAfterIRRoundTrip) {
    using Constant = ov::op::v0::Constant;
    using Convert = ov::op::v0::Convert;
    using MatMul = ov::op::v0::MatMul;
    using Multiply = ov::op::v1::Multiply;
    const bool code_three = GetParam();
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, width});
    std::vector<float> matrix(width * width, 1.f / 16);
    for (size_t stride = 1; stride < width; stride *= 2)
        for (size_t row = 0; row < width; ++row)
            for (size_t col = 0; col < width; ++col)
                if (row & col & stride)
                    matrix[row * width + col] *= -1;
    const auto rotation = std::make_shared<MatMul>(input, Constant::create(ov::element::f32, {width, width}, matrix));
    rotation->set_friendly_name("hadamard_rotation");
    mark_hadamard_block(*rotation, width);
    const auto ref_input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, width});
    ov::Output<ov::Node> ref_rotation = ref_input;
    if (code_three) {
        const auto axis = Constant::create(ov::element::i64, {}, {1});
        for (size_t stride = 1; stride < width; stride *= 2) {
            std::vector<int64_t> permutation(width);
            std::vector<float> signs(width);
            for (size_t col = 0; col < width; ++col) {
                permutation[col] = col ^ stride;
                signs[col] = col & stride ? -1.f : 1.f;
            }
            const auto swapped =
                std::make_shared<ov::op::v8::Gather>(ref_rotation,
                                                     Constant::create(ov::element::i64, {width}, permutation),
                                                     axis);
            const auto signed_input =
                std::make_shared<Multiply>(ref_rotation, Constant::create(ov::element::f32, {width}, signs));
            ref_rotation = std::make_shared<ov::op::v1::Add>(signed_input, swapped);
        }
        ref_rotation = std::make_shared<Multiply>(ref_rotation, Constant::create(ov::element::f32, {}, {1.f / 16}));
    } else {
        ref_rotation = std::make_shared<MatMul>(ref_input, Constant::create(ov::element::f32, {width, width}, matrix));
    }

    ov::OutputVector outputs, ref_outputs;
    for (size_t branch = 0; branch < 2; ++branch) {
        auto source = ternary(2, branch, code_three && branch == 1);
        source.source.shape = {1, width};
        auto leaf = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<GGUFConstant>(source.source)},
                                                ov::ParameterVector{});
        ASSERT_TRUE(pass::PreserveGGUFFileWeights().run_on_model(leaf));
        const auto weight = leaf->get_result()->input_value(0);
        weight.get_node()->set_friendly_name(branch == 0 ? "ternary_weight" : "code_three_weight");
        outputs.push_back(std::make_shared<MatMul>(rotation, weight, false, true));
        expected.push_back(std::accumulate(source.values.begin(), source.values.end(), 0.f) / 16);

        const std::vector<float> scales{(branch + 1) * 0.25f,
                                        (branch + 2) * 0.25f,
                                        (branch + 2) * 0.25f,
                                        (branch + 3) * 0.25f};
        std::vector<uint8_t> codes;
        for (size_t col = 0; col < width; ++col)
            codes.push_back(static_cast<uint8_t>(1 + source.values[col] / scales[col / 64]));
        const auto packed = Constant::create(ov::element::u2, {1, 4, 64}, codes);
        const auto zero = Constant::create(ov::element::u8, code_three ? ov::Shape{1, 4, 1} : ov::Shape{}, {1});
        const auto shifted = std::make_shared<ov::op::v1::Subtract>(std::make_shared<Convert>(packed, ov::element::f16),
                                                                    std::make_shared<Convert>(zero, ov::element::f16));
        const auto scaled = std::make_shared<Multiply>(shifted, Constant::create(ov::element::f16, {1, 4, 1}, scales));
        const auto reshaped =
            std::make_shared<ov::op::v1::Reshape>(scaled,
                                                  Constant::create<int64_t>(ov::element::i64, {2}, {1, width}),
                                                  false);
        ref_outputs.push_back(
            std::make_shared<MatMul>(ref_rotation, std::make_shared<Convert>(reshaped, ov::element::f32), false, true));
    }
    model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    ASSERT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(model), 2);
    std::ostringstream xml, bin;
    ov::pass::Serialize(xml, bin).run_on_model(model);
    const auto payload = bin.str();
    ov::Tensor weights(ov::element::u8, {payload.size()});
    std::memcpy(weights.data(), payload.data(), payload.size());
    model = ov::Core().read_model(xml.str(), weights);
    ASSERT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(model), 2);
    model_ref = std::make_shared<ov::Model>(ref_outputs, ov::ParameterVector{ref_input});

    if (code_three) {
        const auto lower = [](std::shared_ptr<ov::Model>& transformed) {
            ov::pass::ConvertGGUFFileWeights().run_on_model(transformed);
        };
        const auto supported = ov::get_supported_nodes(model, lower, [](const auto&) {
            return true;
        });
        EXPECT_EQ(supported.count("ternary_weight"), 1);
        EXPECT_EQ(supported.count("code_three_weight"), 1);
        EXPECT_EQ(supported.count("hadamard_rotation"), 1);

        bool rejected_gather = false;
        const auto without_gather = ov::get_supported_nodes(model, lower, [&](const auto& node) {
            if (ov::is_type<ov::op::v8::Gather>(node) &&
                ov::is_type<ov::op::v0::Parameter>(node->get_input_node_shared_ptr(0))) {
                rejected_gather = true;
                return false;
            }
            return true;
        });
        EXPECT_TRUE(rejected_gather);
        EXPECT_EQ(without_gather.count("hadamard_rotation"), 0);

        std::shared_ptr<ov::Node> replacement;
        const auto lower_and_find_zero_point = [&](std::shared_ptr<ov::Model>& transformed) {
            lower(transformed);
            const auto projection = transformed->get_results().front()->get_input_node_shared_ptr(0);
            ov::traverse_nodes({projection->get_input_node_shared_ptr(1)}, [&](const auto& node) {
                if (ov::is_type<ov::op::v1::Subtract>(node)) {
                    replacement = node->get_input_node_shared_ptr(1);
                }
            });
            ASSERT_TRUE(ov::is_type<Convert>(replacement));
            EXPECT_EQ(replacement->get_input_shape(0), (ov::Shape{1, 4, 1}));
        };
        const auto restricted = ov::get_supported_nodes(model, lower_and_find_zero_point, [&](const auto& node) {
            return node != replacement;
        });
        EXPECT_EQ(restricted.count("ternary_weight"), 0);
        EXPECT_EQ(restricted.count("code_three_weight"), 1);
    }
}

INSTANTIATE_TEST_SUITE_P(GGUFWeightNormalization,
                         GGUFSharedTernaryProjections,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "CodeThree" : "Ternary";
                         });

TEST(GGUFWeightNormalization, PreserveFileWeightsUsesRowViewsAndKeepsPackedU2Native) {
    using Constant = ov::op::v0::Constant;
    using FileWeight = ov::op::internal::GGUFFileWeight;
    constexpr size_t row_bytes = 68;
    std::shared_ptr<ov::Model> model;
    const uint8_t* source_bytes = nullptr;
    const auto packed_u2 = ternary(1, 0);
    {
        GgufWeight source;
        source.shape = {3, 64};
        source.qtype = GGUF_TYPE_Q8_0;
        source.source_name = "blk.0.ffn_down.weight";
        source.data = ov::Tensor(ov::element::u8, {3 * row_bytes});
        auto* bytes = source.data.data<uint8_t>();
        source_bytes = bytes;
        const auto scale = ov::float16(0.5f).to_bits();
        for (size_t block = 0; block < 6; ++block) {
            std::memcpy(bytes + block * 34, &scale, sizeof(scale));
            std::fill_n(bytes + block * 34 + 2, 32, static_cast<uint8_t>(block + 1));
        }
        auto leaf = std::make_shared<GGUFConstant>(source);
        auto rows =
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{row_slice(leaf, 2, 3), row_slice(leaf, 0, 1)}, 0);
        std::vector<int64_t> columns(32);
        std::iota(columns.begin(), columns.end(), 32);
        auto selected = std::make_shared<ov::op::v8::Gather>(rows,
                                                             Constant::create(ov::element::i64, {32}, columns),
                                                             Constant::create(ov::element::i64, {}, {1}));
        model =
            std::make_shared<ov::Model>(ov::OutputVector{selected, std::make_shared<GGUFConstant>(packed_u2.source)},
                                        ov::ParameterVector{});
    }
    auto eager = model->clone();
    normalize(eager);
    ASSERT_TRUE(pass::PreserveGGUFFileWeights().run_on_model(model));
    EXPECT_FALSE(pass::PreserveGGUFFileWeights().run_on_model(model));
    EXPECT_EQ(count_ops_of_type<GGUFConstant>(model), 0);
    EXPECT_EQ(count_ops_of_type<FileWeight>(model), 2);
    const auto packed_type = model->get_results().back()->get_input_node_shared_ptr(0)->get_input_element_type(0);
    EXPECT_TRUE(ov::element::is_gguf_block(packed_type));
    EXPECT_EQ(count_ops_of_type<ov::op::v8::Gather>(model), 0);
    const auto weight = ov::as_type_ptr<FileWeight>(model->get_results().front()->get_input_node_shared_ptr(0));
    ASSERT_NE(weight, nullptr);
    ASSERT_EQ(weight->get_input_size(), 2);
    for (size_t index = 0; index < 2; ++index) {
        const auto fragment = ov::as_type_ptr<Constant>(weight->get_input_node_shared_ptr(index));
        ASSERT_NE(fragment, nullptr);
        EXPECT_EQ(fragment->get_data_ptr<uint8_t>(), source_bytes + (index == 0 ? 2 * row_bytes : 0));
        EXPECT_EQ(fragment->get_byte_size(), row_bytes);
    }
    auto converted = model->clone();
    model.reset();
    ASSERT_TRUE(ov::pass::ConvertGGUFFileWeights().run_on_model(converted));
    const auto actual = evaluate(converted);
    const auto expected = evaluate(eager);
    std::vector<float> selected_values(64, 1.f);
    std::fill_n(selected_values.begin(), 32, 3.f);
    expect_values(actual[0], selected_values);
    expect_values(actual[1], packed_u2.values);
    for (size_t index = 0; index < actual.size(); ++index) {
        ASSERT_EQ(actual[index].get_shape(), expected[index].get_shape());
        EXPECT_EQ(std::memcmp(actual[index].data(), expected[index].data(), actual[index].get_byte_size()), 0);
    }
}

TEST(GGUFWeightNormalization, FileWeightClonesEvictOnlyConsumedMappedFragments) {
    class TrackedMapping : public ov::MappedMemory {
    public:
        explicit TrackedMapping(size_t size) : storage(size) {}
        const std::byte* data() const noexcept override {
            return storage.data();
        }
        std::byte* data() noexcept override {
            return storage.data();
        }
        size_t size() const noexcept override {
            return storage.size();
        }
        void hint_evict(size_t offset, size_t size) noexcept override {
            evictions.emplace_back(offset, size);
        }
        ov::util::PrefetchToken hint_prefetch(size_t, size_t) noexcept override {
            return {};
        }

        std::vector<std::byte> storage;
        std::vector<std::pair<size_t, size_t>> evictions;
    };
    for (const bool select_columns : {false, true}) {
        SCOPED_TRACE(select_columns);
        auto source = ternary(4, 0);
        constexpr size_t offset = 64;
        constexpr size_t row_bytes = 36;
        const auto mapping = std::make_shared<TrackedMapping>(offset + source.source.data.get_byte_size());
        std::memcpy(mapping->data() + offset, source.source.data.data(), source.source.data.get_byte_size());
        source.source.data =
            ov::Tensor(ov::Tensor(ov::element::u8, {4 * row_bytes}, mapping->data() + offset), mapping);
        source.source.mapped = mapping;
        std::shared_ptr<ov::Node> output = std::make_shared<GGUFConstant>(source.source);
        if (select_columns) {
            output =
                std::make_shared<ov::op::v0::Concat>(ov::OutputVector{row_slice(output, 2, 4), row_slice(output, 0, 1)},
                                                     0);
            std::vector<int64_t> columns(64);
            std::iota(columns.begin(), columns.end(), 64);
            output = std::make_shared<ov::op::v8::Gather>(output,
                                                          ov::op::v0::Constant::create(ov::element::i64, {64}, columns),
                                                          ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
        }
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{output}, ov::ParameterVector{});
        const auto eager = model->clone();
        normalize(eager);
        const auto expected = evaluate(eager);
        mapping->evictions.clear();
        ASSERT_TRUE(pass::PreserveGGUFFileWeights().run_on_model(model));
        EXPECT_TRUE(mapping->evictions.empty());
        const auto saved_bytes = mapping->storage;
        const std::vector<std::pair<size_t, size_t>> expected_evictions =
            select_columns
                ? std::vector<std::pair<size_t, size_t>>{{offset + 2 * row_bytes, 2 * row_bytes}, {offset, row_bytes}}
                : std::vector<std::pair<size_t, size_t>>{{offset, 4 * row_bytes}};
        for (size_t repetition = 0; repetition < 2; ++repetition) {
            mapping->evictions.clear();
            const auto converted = model->clone();
            ASSERT_TRUE(ov::pass::ConvertGGUFFileWeights().run_on_model(converted));
            EXPECT_EQ(mapping->evictions, expected_evictions);
            EXPECT_EQ(mapping->storage, saved_bytes);
            EXPECT_EQ(count_ops_of_type<ov::op::internal::GGUFFileWeight>(model), 1);
            const auto actual = evaluate(converted);
            ASSERT_EQ(actual[0].get_shape(), expected[0].get_shape());
            EXPECT_EQ(std::memcmp(actual[0].data(), expected[0].data(), actual[0].get_byte_size()), 0);
        }
    }
}

TEST(GGUFWeightNormalization, NestedConcatSlicesAndGatherFoldBeforeRepacking) {
    const auto a = ternary(2, 0), b = ternary(3, 1, true);
    const auto concat = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{std::make_shared<GGUFConstant>(a.source), std::make_shared<GGUFConstant>(b.source)},
        0);
    const auto slice = row_slice(concat, 1, 5);
    const auto indices = ov::op::v0::Constant::create(ov::element::i64, {3}, {3, 0, 3});
    const auto rows =
        std::make_shared<ov::op::v8::Gather>(slice, indices, ov::op::v0::Constant::create(ov::element::i64, {}, {0}));
    std::vector<int64_t> order;
    for (int64_t i = 64; i < 128; ++i)
        order.push_back(i);
    for (int64_t i = 0; i < 64; ++i)
        order.push_back(i);
    const auto columns =
        std::make_shared<ov::op::v8::Gather>(rows,
                                             ov::op::v0::Constant::create(ov::element::i64, {128}, order),
                                             ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{columns}, ov::ParameterVector{});
    auto values = a.values;
    values.insert(values.end(), b.values.begin(), b.values.end());
    std::vector<float> expected;
    for (size_t row : {4, 1, 4})
        for (const auto column : order)
            expected.push_back(values[row * 128 + column]);
    normalize(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v0::Concat>(model), 0);
    EXPECT_EQ(count_ops_of_type<ov::op::v8::Gather>(model), 0);
    EXPECT_EQ(count_ops_of_type<ov::op::v8::Slice>(model), 0);
    expect_values(evaluate(model)[0], expected);
}

TEST(GGUFWeightNormalization, UnalignedColumnGatherPreservesLogicalValues) {
    const auto a = ternary(2, 0);
    std::vector<int64_t> order(128);
    std::iota(order.begin(), order.end(), 0);
    std::rotate(order.begin(), order.begin() + 1, order.end());
    const auto gather =
        std::make_shared<ov::op::v8::Gather>(std::make_shared<GGUFConstant>(a.source),
                                             ov::op::v0::Constant::create(ov::element::i64, {128}, order),
                                             ov::op::v0::Constant::create(ov::element::i64, {}, {1}));
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{});
    normalize(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v8::Gather>(model), 1);
    std::vector<float> expected;
    for (size_t row = 0; row < 2; ++row)
        for (auto col : order)
            expected.push_back(a.values[row * 128 + col]);
    expect_values(evaluate(model)[0], expected);
}

TEST(GGUFWeightNormalization, SharedProjectionsPreserveUnequalSizesTiesAndCodeThree) {
    const auto a = ternary(2, 0), b = ternary(3, 1, true), c = ternary(1, 2);
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 128});
    const auto shared = std::make_shared<GGUFConstant>(a.source);
    ov::OutputVector outputs;
    for (const auto& weight : ov::OutputVector{shared,
                                               std::make_shared<GGUFConstant>(b.source),
                                               std::make_shared<GGUFConstant>(c.source),
                                               shared})
        outputs.push_back(std::make_shared<ov::op::v0::MatMul>(input, weight, false, true));
    const auto model = std::make_shared<ov::Model>(outputs, ov::ParameterVector{input});
    normalize(model);
    normalize_u2_zero_points(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v0::MatMul>(model), 1);
    EXPECT_EQ(count_ops_of_type<ov::op::v1::Subtract>(model), 1);
    ov::Tensor x(ov::element::f32, {2, 128});
    for (size_t i = 0; i < x.get_size(); ++i)
        x.data<float>()[i] = (static_cast<int>(i % 11) - 5) * 0.125f;
    const auto result = evaluate(model, {x});
    std::array<const TernarySource*, 4> sources{&a, &b, &c, &a};
    for (size_t out = 0; out < 4; ++out) {
        std::vector<float> expected;
        for (size_t token = 0; token < 2; ++token)
            for (size_t row = 0; row < sources[out]->source.shape[0]; ++row) {
                float sum = 0;
                for (size_t col = 0; col < 128; ++col)
                    sum += x.data<float>()[token * 128 + col] * sources[out]->values[row * 128 + col];
                expected.push_back(sum);
            }
        expect_values(result[out], expected);
    }
}

TEST(GGUFWeightNormalization, MixedWeightTypesKeepSeparateCompressedProjections) {
    const auto a = ternary(2, 0);
    ov::Tensor plain(ov::element::f32, {3, 128});
    std::fill_n(plain.data<float>(), plain.get_size(), 0.5f);
    auto b = GgufWeight(plain);
    b.source_name = "blk.0.attn_b.weight";
    const auto concat = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{std::make_shared<GGUFConstant>(a.source), std::make_shared<GGUFConstant>(b)},
        0);
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 128});
    const auto mm = std::make_shared<ov::op::v0::MatMul>(input, concat, false, true);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{mm}, ov::ParameterVector{input});
    normalize(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v0::MatMul>(model), 2);
    ov::Tensor x(ov::element::f32, {1, 128});
    std::fill_n(x.data<float>(), 128, 1.f);
    const auto result = evaluate(model, {x});
    std::vector<float> expected;
    for (size_t row = 0; row < 2; ++row)
        expected.push_back(std::accumulate(a.values.begin() + row * 128, a.values.begin() + (row + 1) * 128, 0.f));
    expected.insert(expected.end(), 3, 64.f);
    expect_values(result[0], expected);
}

TEST(GGUFWeightNormalization, PlainRowViewsAndConcatsPreserveValues) {
    for (const auto& shape : {ov::Shape{4}, ov::Shape{4, 3}}) {
        ov::Tensor data(ov::element::f32, shape);
        std::iota(data.data<float>(), data.data<float>() + data.get_size(), 1.f);
        auto raw = GgufWeight(data);
        raw.source_name = "blk.0.bias";
        const auto leaf = std::make_shared<GGUFConstant>(raw);
        const auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{leaf, row_slice(leaf, 1, 3)}, 0);
        const auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{});
        normalize(model);
        const auto row_size = data.get_size() / shape[0];
        std::vector<float> expected(data.data<float>(), data.data<float>() + data.get_size());
        expected.insert(expected.end(), data.data<float>() + row_size, data.data<float>() + 3 * row_size);
        EXPECT_EQ(count_ops_of_type<ov::op::v0::Concat>(model), 0);
        expect_values(evaluate(model)[0], expected);
    }
}

TEST(GGUFWeightNormalization, Q5KWeightAndBiasPoliciesRemainSeparate) {
    GgufWeight source;
    source.qtype = GGUF_TYPE_Q5_K;
    source.shape = {1, 256};
    source.data = ov::Tensor(ov::element::u8, {176});
    std::memset(source.data.data(), 1, 176);
    for (const bool bias_first : {false, true}) {
        source.source_name = "blk.0.ffn_up.weight";
        const auto weight = std::make_shared<GGUFConstant>(source);
        source.source_name = "blk.0.attn_q.bias";
        const auto bias = std::make_shared<GGUFConstant>(source);
        const auto inputs = bias_first ? ov::OutputVector{bias, weight} : ov::OutputVector{weight, bias};
        const auto model =
            std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Concat>(inputs, 0)},
                                        ov::ParameterVector{});
        const auto reference =
            std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Concat>(
                                            bias_first ? ov::OutputVector{bias->materialize(), weight->materialize()}
                                                       : ov::OutputVector{weight->materialize(), bias->materialize()},
                                            0)},
                                        ov::ParameterVector{});
        const auto expected = evaluate(reference)[0];
        normalize(model);
        EXPECT_EQ(count_ops_of_type<ov::op::v0::Concat>(model), 1);
        expect_values(
            evaluate(model)[0],
            std::vector<float>(expected.data<const float>(), expected.data<const float>() + expected.get_size()));
    }
}

TEST(GGUFWeightNormalization, LargePositiveSliceStepDoesNotOverflow) {
    const auto raw = ternary(3, 0);
    const auto slice = row_slice(std::make_shared<GGUFConstant>(raw.source), 1, 3, std::numeric_limits<int64_t>::max());
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{slice}, ov::ParameterVector{});
    normalize(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v8::Slice>(model), 0);
    expect_values(evaluate(model)[0], std::vector<float>(raw.values.begin() + 128, raw.values.begin() + 256));
}

TEST(GGUFWeightNormalization, RankOneQuantizedViewsUseLogicalFallback) {
    auto raw = ternary(1, 0);
    raw.source.shape = {128};
    const auto model =
        std::make_shared<ov::Model>(ov::OutputVector{row_slice(std::make_shared<GGUFConstant>(raw.source), 1, 4)},
                                    ov::ParameterVector{});
    normalize(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v8::Slice>(model), 1);
    expect_values(evaluate(model)[0], std::vector<float>(raw.values.begin() + 1, raw.values.begin() + 4));
}

TEST(GGUFWeightNormalization, DeferredTwoBitProjectionPreservesRankThreeLowering) {
    const ov::PartialShape shape{2, 1, -1, 256};
    for (const auto type : {GGUF_TYPE_Q2_0, GGUF_TYPE_PQ2_0, GGUF_TYPE_PTQ1_0, GGUF_TYPE_Q2_K}) {
        SCOPED_TRACE(type);
        auto source = ternary(3, 0).source;
        source.shape = {3, 256};
        source.qtype = type;
        const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
        auto tensors =
            std::make_shared<TensorMap>(TensorMap{{"x", input}, {"w", std::make_shared<GGUFConstant>(source)}});
        const auto decoder = std::make_shared<ov_gguf_test::SingleOpDecoder>(
            "GGML_OP_MUL_MAT",
            std::vector<ov_gguf_test::TensorDesc>{{"w", ov::element::f32, {1, 1, 3, 256}},
                                                  {"x", ov::element::f32, shape}},
            std::vector<ov_gguf_test::TensorDesc>{},
            ov_gguf_test::TensorDesc{"y", ov::element::f32, ov::PartialShape::dynamic()},
            std::map<std::string, ov::Any>{});
        const auto output = op::translate_mulmat(NodeContext(decoder, tensors, std::make_shared<ConstantCache>()))[0];
        EXPECT_EQ(output.get_partial_shape(), (ov::PartialShape{2, 1, -1, 3}));
        const auto mm = ov::as_type_ptr<ov::op::v0::MatMul>(output.get_node()->get_input_node_shared_ptr(0));
        ASSERT_TRUE(mm);
        EXPECT_EQ(mm->get_output_partial_shape(0), (ov::PartialShape{2, -1, 3}));
    }
}

using QuantCase = std::tuple<GgufTensorType, size_t, size_t>;
class GGUFWeightFormatNormalization : public testing::TestWithParam<QuantCase> {};
TEST_P(GGUFWeightFormatNormalization, ConcatenatesRawRowsWithoutFloatWeightExpansion) {
    const auto type = std::get<0>(GetParam());
    const auto block = std::get<1>(GetParam());
    const auto bytes = std::get<2>(GetParam());
    auto source = [&](size_t rows, uint8_t seed) {
        GgufWeight weight;
        weight.qtype = type;
        weight.shape = {rows, 256};
        weight.source_name = "blk.0.attn_q.weight";
        weight.data = ov::Tensor(ov::element::u8, {rows * (256 / block) * bytes});
        std::memset(weight.data.data(), seed, weight.data.get_byte_size());
        return weight;
    };
    const auto a = source(2, 1);
    const auto b = source(3, 2);
    const auto concat = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{std::make_shared<GGUFConstant>(a), std::make_shared<GGUFConstant>(b)},
        0);
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{concat}, ov::ParameterVector{});
    const auto reference = std::make_shared<ov::Model>(
        ov::OutputVector{
            std::make_shared<ov::op::v0::Concat>(ov::OutputVector{make_weight_node(a), make_weight_node(b)}, 0)},
        ov::ParameterVector{});
    const auto expected = evaluate(reference)[0];
    normalize(model);
    EXPECT_EQ(count_ops_of_type<ov::op::v0::Concat>(model), 0);
    const auto actual = evaluate(model)[0];
    ASSERT_EQ(actual.get_shape(), expected.get_shape());
    for (size_t i = 0; i < expected.get_size(); ++i)
        EXPECT_FLOAT_EQ(actual.data<const float>()[i], expected.data<const float>()[i]) << i;
    bool combined = false;
    for (const auto& node : model->get_ordered_ops())
        if (const auto constant = ov::as_type_ptr<ov::op::v0::Constant>(node)) {
            const auto& shape = constant->get_shape();
            combined |= shape.size() >= 2 && shape[0] == 5 && constant->get_element_type() != ov::element::f32;
        }
    EXPECT_TRUE(combined);
}
INSTANTIATE_TEST_SUITE_P(AllNativeQuantFormats,
                         GGUFWeightFormatNormalization,
                         testing::Values(QuantCase{GGUF_TYPE_Q1_0, 128, 18},
                                         QuantCase{GGUF_TYPE_Q4_0, 32, 18},
                                         QuantCase{GGUF_TYPE_Q4_1, 32, 20},
                                         QuantCase{GGUF_TYPE_Q5_0, 32, 22},
                                         QuantCase{GGUF_TYPE_Q5_1, 32, 24},
                                         QuantCase{GGUF_TYPE_Q8_0, 32, 34},
                                         QuantCase{GGUF_TYPE_Q8_1, 32, 36},
                                         QuantCase{GGUF_TYPE_Q2_K, 256, 84},
                                         QuantCase{GGUF_TYPE_Q3_K, 256, 110},
                                         QuantCase{GGUF_TYPE_Q4_K, 256, 144},
                                         QuantCase{GGUF_TYPE_Q5_K, 256, 176},
                                         QuantCase{GGUF_TYPE_Q6_K, 256, 210},
                                         QuantCase{GGUF_TYPE_Q8_K, 256, 292},
                                         QuantCase{GGUF_TYPE_MXFP4, 32, 17},
                                         QuantCase{GGUF_TYPE_Q2_0, 64, 18},
                                         QuantCase{GGUF_TYPE_PQ2_0, 128, 34},
                                         QuantCase{GGUF_TYPE_PTQ1_0, 128, 28}));

TEST(GGUFWeightNormalization, RawMappedSourceSurvivesLoaderRelease) {
    const auto generated = ternary(2, 0);
    std::vector<uint8_t> bytes(generated.source.data.get_byte_size());
    std::memcpy(bytes.data(), generated.source.data.data(), bytes.size());
    const auto path = ov::test::utils::generateTestFilePrefix() + ".gguf";
    ov_gguf_test::GgufWriter writer;
    writer.raw_tensor("blk.0.attn_q.weight", {128, 2}, GGUF_TYPE_Q2_0, bytes);
    ASSERT_TRUE(writer.write(path));
    std::shared_ptr<GGUFConstant> node;
    {
        const auto loaded = get_gguf_data(path);
        const auto& weights = std::get<1>(loaded);
        ASSERT_EQ(weights.size(), 1);
        const auto& source = weights.at("blk.0.attn_q.weight");
        EXPECT_EQ(source.shape, (ov::Shape{2, 128}));
        EXPECT_EQ(source.data.get_byte_size(), bytes.size());
        node = std::make_shared<GGUFConstant>(source);
    }
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{});
    node.reset();
    normalize(model);
    expect_values(evaluate(model)[0], generated.values);
    ASSERT_TRUE(std::filesystem::is_regular_file(path));
    EXPECT_TRUE(std::filesystem::remove(path));
}

}  // namespace
