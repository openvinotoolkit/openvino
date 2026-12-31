// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <algorithm>
#include <utility>

#include "openvino/op/ops.hpp"
#include "openvino/pass/graph_rewrite.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "partitioning/patterns/opt.hpp"
#include "util.hpp"

namespace {

using namespace ov;
using namespace ov::npuw::patterns::opt;

std::shared_ptr<Model> make_model(element::Type type, size_t group_size, size_t scale_groups = 2) {
    const auto precision = group_size == 16 ? element::f32 : element::f16;
    auto act = std::make_shared<op::v0::Parameter>(element::f32, Shape{2, 2 * group_size});
    auto codes = std::make_shared<op::v0::Parameter>(type, Shape{2, 2, group_size});
    auto scale = std::make_shared<op::v0::Parameter>(element::f16, Shape{2, scale_groups, 1});
    ParameterVector params{act, codes, scale};
    Output<Node> weights = std::make_shared<op::v0::Convert>(codes, precision);
    Output<Node> factor = scale;
    if (type == element::u4) {
        auto zero = std::make_shared<op::v0::Parameter>(element::u8, Shape{2, 2, 1});
        params.push_back(zero);
        weights = std::make_shared<op::v1::Subtract>(weights, std::make_shared<op::v0::Convert>(zero, precision));
    }
    if (precision == element::f32) {
        factor = std::make_shared<op::v0::Convert>(scale, precision);
    }
    auto mul = std::make_shared<op::v1::Multiply>(weights, factor);
    auto shape = std::make_shared<op::v3::ShapeOf>(act);
    Output<Node> table = std::make_shared<op::v1::Reshape>(mul, shape, false);
    if (precision == element::f16) {
        table = std::make_shared<op::v0::Convert>(table, element::f32);
    }
    auto mm = std::make_shared<op::v0::MatMul>(act, table, false, true);
    return std::make_shared<Model>(OutputVector{mm}, params);
}

void rewrite(const std::shared_ptr<Model>& model, Context& ctx) {
    pass::GraphRewrite pass;
    pass.add_matcher<UnpackSmallGroups>(std::ref(ctx));
    pass.run_on_model(model);
}

TEST(UnpackSmallGroupsTest, ReplacesGroupedWeightsWithFlattenedClosure) {
    for (const auto& layout :
         {std::make_pair(element::u4, 32), std::make_pair(element::i8, 16), std::make_pair(element::i8, 32)}) {
        const auto model = make_model(layout.first, layout.second);
        const auto params = model->get_parameters();
        Context ctx(model, 1);
        rewrite(model, ctx);
        ASSERT_EQ(ctx.params_to_unpack.size(), 1u);
        const auto& [table, sources] = *ctx.params_to_unpack.begin();
        EXPECT_EQ(sources.w, params[1]);
        EXPECT_EQ(sources.s, params[2]);
        EXPECT_EQ(sources.z, layout.first == element::u4 ? params[3] : nullptr);
        EXPECT_EQ(table->get_shape(), params.front()->get_shape());
        EXPECT_EQ(table->get_element_type(), element::f16);
        model->add_parameters({table});
        for (size_t i = 1; i < params.size(); ++i) {
            model->remove_parameter(params[i]);
        }
        model->validate_nodes_and_infer_types();
        const auto mm = model->get_result()->input_value(0).get_node_shared_ptr();
        EXPECT_EQ(mm->get_input_element_type(1), element::f32);
        EXPECT_EQ(mm->input_value(1).get_node()->input_value(0).get_node_shared_ptr(), table);
    }
}

TEST(UnpackSmallGroupsTest, KeepsFunctionInputs) {
    const auto model = make_model(element::u4, 32);
    Context ctx(model, 2);
    rewrite(model, ctx);
    EXPECT_TRUE(ctx.params_to_unpack.empty());
}

TEST(UnpackSmallGroupsTest, KeepsSharedScale) {
    const auto model = make_model(element::i8, 16);
    model->add_output(model->get_parameters()[2]);
    Context ctx(model, 1);
    rewrite(model, ctx);
    EXPECT_TRUE(ctx.params_to_unpack.empty());
}

TEST(UnpackSmallGroupsTest, KeepsBroadcastScalesAndLargerGroups) {
    for (const auto& model : {make_model(element::u4, 32, 1), make_model(element::i8, 64)}) {
        Context ctx(model, 1);
        rewrite(model, ctx);
        EXPECT_TRUE(ctx.params_to_unpack.empty());
    }
}

TEST(UnpackSmallGroupsTest, UnpacksAtHalfPrecisionPartitionBoundary) {
    for (const auto& layout : {std::make_pair(element::i8, 16), std::make_pair(element::u4, 32)}) {
        auto model = make_model(layout.first, layout.second);
        auto table = model->get_result()->input_value(0).get_node()->input_value(1);
        auto boundary = std::make_shared<op::v0::Convert>(table, element::f16);
        model = std::make_shared<Model>(OutputVector{boundary}, model->get_parameters());
        Context ctx(model, 1);
        rewrite(model, ctx);
        ASSERT_EQ(ctx.params_to_unpack.size(), 1u);
        EXPECT_EQ(boundary->input_value(0).get_node()->input_value(0).get_node_shared_ptr(),
                  ctx.params_to_unpack.begin()->first);
    }
}

TEST(UnpackSmallGroupsTest, KeepsFullPrecisionWhenTableIsAlsoAnOutput) {
    const auto model = make_model(element::i8, 16);
    model->add_output(model->get_result()->input_value(0).get_node()->input_value(1));
    Context ctx(model, 1);
    rewrite(model, ctx);
    EXPECT_TRUE(ctx.params_to_unpack.empty());
}

TEST(UnpackSmallGroupsTest, UnpacksLowNibbleFirstWithUnsignedZeroPoints) {
    Tensor codes(element::u4, {2, 2, 32});
    Tensor zeros(element::u8, {2, 2, 1});
    Tensor scales(element::f16, {2, 2, 1});
    Tensor table(element::f16, {2, 64});
    std::fill_n(static_cast<uint8_t*>(codes.data()), codes.get_byte_size(), 0xe3);
    for (size_t g = 0; g < 4; ++g) {
        zeros.data<uint8_t>()[g] = 7 * g;
        scales.data<float16>()[g] = float16(0.25f * (g + 1));
    }
    npuw::util::unpack(get_tensor_impl(codes), get_tensor_impl(zeros), get_tensor_impl(scales), get_tensor_impl(table));
    for (size_t i = 0; i < table.get_size(); ++i) {
        const int group = i / 32;
        const int code = i % 2 ? 14 : 3;
        EXPECT_EQ(table.data<float16>()[i], float16((code - 7 * group) * 0.25f * (group + 1)));
    }
}

TEST(UnpackSmallGroupsTest, UnpacksTwoZeroPointsPerByte) {
    Tensor codes(element::u4, {1, 3, 32});
    Tensor zeros(element::u4, {1, 3, 1});
    Tensor scales(element::f16, {1, 3, 1});
    Tensor table(element::f16, {1, 96});
    std::fill_n(static_cast<uint8_t*>(codes.data()), codes.get_byte_size(), 0x55);
    static_cast<uint8_t*>(zeros.data())[0] = 0xf1;
    static_cast<uint8_t*>(zeros.data())[1] = 0x06;
    std::fill_n(scales.data<float16>(), 3, float16(0.5f));
    npuw::util::unpack(get_tensor_impl(codes), get_tensor_impl(zeros), get_tensor_impl(scales), get_tensor_impl(table));
    const float expected[] = {2.f, -5.f, -0.5f};
    for (size_t i = 0; i < table.get_size(); ++i)
        EXPECT_EQ(table.data<float16>()[i], float16(expected[i / 32]));
}

TEST(UnpackSmallGroupsTest, UnpacksSignedGroups) {
    for (size_t size : {16, 32}) {
        Tensor codes(element::i8, {2, 2, size});
        Tensor scales(element::f16, {2, 2, 1});
        Tensor table(element::f16, {2, 2 * size});
        for (size_t i = 0; i < codes.get_size(); ++i) {
            codes.data<int8_t>()[i] = static_cast<int>(i) - 64;
        }
        for (size_t g = 0; g < 4; ++g) {
            scales.data<float16>()[g] = float16(0.25f * (g + 1));
        }
        npuw::util::unpack(get_tensor_impl(codes), get_tensor_impl(scales), get_tensor_impl(table));
        for (size_t i = 0; i < table.get_size(); ++i) {
            EXPECT_EQ(table.data<float16>()[i], float16((static_cast<int>(i) - 64) * 0.25f * (i / size + 1)));
        }
    }
}

}  // namespace
