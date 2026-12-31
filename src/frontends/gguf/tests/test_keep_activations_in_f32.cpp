// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gtest/gtest.h"
#include "openvino/core/model.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "pass/keep_activations_in_f32.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {

using namespace ov::op;

struct ActivationModel {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> weight, activation, product, shape, reshaped;
};

ActivationModel activation_model(const std::string& precision) {
    ActivationModel m;
    const auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    m.activation = std::make_shared<v0::Abs>(x);
    m.weight = std::make_shared<v0::Convert>(v0::Constant::create(ov::element::f16, {4, 4}, {1.f}), ov::element::f32);
    m.product = std::make_shared<v0::MatMul>(m.activation, m.weight);
    m.shape = std::make_shared<v3::ShapeOf>(x);
    m.reshaped = std::make_shared<v1::Reshape>(m.product, m.shape, false);
    m.model = std::make_shared<ov::Model>(ov::OutputVector{m.reshaped}, ov::ParameterVector{x});
    if (!precision.empty())
        m.model->set_rt_info(precision, {"gguf_mmproj", "vision.activation_precision"});
    return m;
}

bool is_protected(const std::shared_ptr<ov::Node>& node) {
    return ov::is_conversion_disabled(node, ov::element::f16);
}

}  // namespace

TEST(GGUFKeepActivationsInF32, MarksFloatingNodesThatDependOnAnInput) {
    const auto m = activation_model("f32");
    ov::frontend::gguf::pass::KeepActivationsInF32().run_on_model(m.model);
    EXPECT_TRUE(is_protected(m.activation));
    EXPECT_TRUE(is_protected(m.product));
    EXPECT_TRUE(is_protected(m.reshaped));
    // Weight subgraphs and integer shape arithmetic keep the plugin's handling.
    EXPECT_FALSE(is_protected(m.weight));
    EXPECT_FALSE(is_protected(m.shape));
    for (const auto& node : m.model->get_parameters())
        EXPECT_FALSE(is_protected(node));
    for (const auto& node : m.model->get_results())
        EXPECT_FALSE(is_protected(node));
}

TEST(GGUFKeepActivationsInF32, LeavesModelsWithoutTheRequestUnchanged) {
    for (const std::string precision : {"", "f16"}) {
        const auto m = activation_model(precision);
        ov::frontend::gguf::pass::KeepActivationsInF32().run_on_model(m.model);
        for (const auto& node : m.model->get_ops())
            EXPECT_FALSE(is_protected(node)) << node->get_friendly_name();
    }
}
