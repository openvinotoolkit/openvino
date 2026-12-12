// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/cpu_opset/x64/pass/disable_fp16_comp_sdpa.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/op/softmax.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/op_conversions/scaled_dot_product_attention_decomposition.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

using namespace ov::intel_cpu;

namespace {

// x -> MatMul (projection) -> Reshape -> Transpose -> SDPA(q, q, q) -> Result, as in a ViT block
std::shared_ptr<ov::Model> make_attention_model() {
    constexpr size_t tokens = 8;
    constexpr size_t heads = 2;
    constexpr size_t head_size = 32;
    constexpr size_t hidden = heads * head_size;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, tokens, hidden});
    auto w = ov::op::v0::Constant::create(ov::element::f32,
                                          ov::Shape{hidden, hidden},
                                          std::vector<float>(hidden * hidden, 0.01F));
    auto proj = std::make_shared<ov::op::v0::MatMul>(x, w);
    proj->set_friendly_name("projection");
    auto shape =
        ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, std::vector<size_t>{1, tokens, heads, head_size});
    auto reshape = std::make_shared<ov::op::v1::Reshape>(proj, shape, false);
    auto order = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
    auto q = std::make_shared<ov::op::v1::Transpose>(reshape, order);
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, q, q, false);
    sdpa->set_friendly_name("sdpa");
    auto result = std::make_shared<ov::op::v0::Result>(sdpa);
    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{x});
}

// The order of the CPU plugin for f16 inference: this pass, ConvertPrecision, later the SDPA decomposition
void run_f16_conversion(const std::shared_ptr<ov::Model>& model, bool with_pass) {
    ov::pass::Manager manager;
    if (with_pass) {
        manager.register_pass<DisableFP16CompSDPA>();
    }
    manager.register_pass<ov::pass::ConvertPrecision>(precisions_map{{ov::element::f32, ov::element::f16}},
                                                      type_to_fuse_map{},
                                                      true,    // keep_precision_sensitive_in_fp32
                                                      false);  // convert_input_output_precision
    manager.register_pass<ov::pass::ScaledDotProductAttentionDecomposition>();
    manager.run_passes(model);
}

std::shared_ptr<ov::Node> find_by_type(const std::shared_ptr<ov::Model>& model, const ov::DiscreteTypeInfo& type) {
    for (const auto& op : model->get_ordered_ops()) {
        if (op->get_type_info() == type) {
            return op;
        }
    }
    return nullptr;
}

std::shared_ptr<ov::Node> find_by_name(const std::shared_ptr<ov::Model>& model, const std::string& name) {
    for (const auto& op : model->get_ordered_ops()) {
        if (op->get_friendly_name() == name) {
            return op;
        }
    }
    return nullptr;
}

}  // namespace

TEST(TransformationTests, DisableFP16CompSDPA_MarksOnlySDPA) {
    auto model = make_attention_model();
    ov::pass::Manager manager;
    manager.register_pass<DisableFP16CompSDPA>();
    manager.run_passes(model);

    ASSERT_TRUE(ov::is_conversion_disabled(find_by_name(model, "sdpa"), ov::element::f16));
    ASSERT_FALSE(ov::is_conversion_disabled(find_by_name(model, "projection"), ov::element::f16));
}

TEST(TransformationTests, DisableFP16CompSDPA_ScoresStayInF32) {
    auto model = make_attention_model();
    run_f16_conversion(model, true);

    const auto softmax = find_by_type(model, ov::op::v8::Softmax::get_type_info_static());
    ASSERT_NE(softmax, nullptr);
    ASSERT_EQ(softmax->get_input_element_type(0), ov::element::f32);
    const auto scale = softmax->get_input_node_shared_ptr(0);  // Multiply(Q x K^T, scale)
    ASSERT_TRUE(ov::is_type<ov::op::v1::Multiply>(scale));
    ASSERT_EQ(scale->get_input_element_type(0), ov::element::f32);  // Q x K^T
    // the projection outside the attention is still converted
    ASSERT_EQ(find_by_name(model, "projection")->get_output_element_type(0), ov::element::f16);
}

TEST(TransformationTests, DisableFP16CompSDPA_WithoutPassScoresAreF16) {
    auto model = make_attention_model();
    run_f16_conversion(model, false);

    const auto softmax = find_by_type(model, ov::op::v8::Softmax::get_type_info_static());
    ASSERT_NE(softmax, nullptr);
    ASSERT_EQ(softmax->get_input_element_type(0), ov::element::f16);
}
