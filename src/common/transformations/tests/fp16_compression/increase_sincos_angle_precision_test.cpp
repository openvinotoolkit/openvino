// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/fp16_compression/increase_sincos_angle_precision.hpp"

#include <gtest/gtest.h>

#include <unordered_set>

#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/pass/manager.hpp"
#include "transformations/convert_precision.hpp"
#include "transformations/fp16_compression/mark_decompression_convert_constant_folding.hpp"

using namespace ov;

namespace {

// not representable in f16
constexpr float freq = 250.3F;

// grid -> Multiply(freqs) -> Add(shift) -> Transpose -> Sin/Cos, as in LTX-Video RoPE tables
std::shared_ptr<Model> make_angle_table(bool with_arithmetic = true, bool with_cos = true) {
    auto grid = std::make_shared<op::v0::Parameter>(element::f32, Shape{1, 64, 4});
    Output<Node> angles = grid;
    if (with_arithmetic) {
        auto freqs = op::v0::Constant::create(element::f32, Shape{1, 1, 4}, {1.F, 16.F, 64.F, freq});
        auto shift = op::v0::Constant::create(element::f32, Shape{}, {-1.F});
        angles = std::make_shared<op::v1::Add>(std::make_shared<op::v1::Multiply>(grid, freqs), shift);
    }
    auto order = op::v0::Constant::create(element::i32, Shape{3}, {0, 2, 1});
    auto transposed = std::make_shared<op::v1::Transpose>(angles, order);
    OutputVector outputs{std::make_shared<op::v0::Sin>(transposed)};
    if (with_cos) {
        outputs.push_back(std::make_shared<op::v0::Cos>(transposed));
    }
    return std::make_shared<Model>(outputs, ParameterVector{grid});
}

// the f16 conversion sequence the CPU plugin uses
void convert_to_f16(const std::shared_ptr<Model>& model, bool disable_rebuild = false) {
    auto constants = std::make_shared<pass::CollectSinCosAngleConstants::ConstantSet>();
    pass::Manager manager;
    manager.register_pass<pass::CollectSinCosAngleConstants>(constants);
    manager.register_pass<pass::KeepConstantsPrecisionAndAddConverts>();
    manager.get_pass_config()->set_callback<pass::KeepConstantsPrecisionAndAddConverts>(
        [constants](const std::shared_ptr<const Node>& node) {
            return constants->count(node.get()) == 0;
        });
    manager.register_pass<pass::ConvertPrecision>(precisions_map{{element::f32, element::f16}},
                                                  type_to_fuse_map{},
                                                  true,
                                                  false);
    manager.register_pass<pass::IncreaseSinCosAnglePrecision>();
    if (disable_rebuild) {
        manager.get_pass_config()->set_callback<pass::IncreaseSinCosAnglePrecision>(
            [](const std::shared_ptr<const Node>&) {
                return true;
            });
    }
    manager.run_passes(model);
    model->validate_nodes_and_infer_types();
}

std::shared_ptr<Node> trig_node(const std::shared_ptr<Model>& model, size_t result) {
    auto node = model->get_results()[result]->get_input_node_shared_ptr(0);
    while (is_type<op::v0::Convert>(node)) {
        node = node->get_input_node_shared_ptr(0);
    }
    EXPECT_TRUE((is_type_any_of<op::v0::Sin, op::v0::Cos>(node)));
    return node;
}

}  // namespace

TEST(IncreaseSinCosAnglePrecisionTest, RebuildsAnglePathInF32) {
    auto model = make_angle_table();
    convert_to_f16(model);

    for (size_t i = 0; i < 2; ++i) {
        const auto trig = trig_node(model, i);
        EXPECT_EQ(trig->get_output_element_type(0), element::f32);

        bool found_freqs = false;
        std::unordered_set<const Node*> visited;
        OutputVector pending{trig->input_value(0)};
        while (!pending.empty()) {
            const auto value = pending.back();
            pending.pop_back();
            if (!visited.insert(value.get_node()).second) {
                continue;
            }
            EXPECT_EQ(value.get_element_type(), element::f32) << value;
            if (const auto constant = as_type_ptr<op::v0::Constant>(value.get_node_shared_ptr())) {
                const auto values = constant->cast_vector<float>();
                found_freqs |= values.size() == 4 && values[3] == freq;
            }
            for (const auto& input : value.get_node()->input_values()) {
                if (input.get_element_type().is_real()) {
                    pending.push_back(input);
                }
            }
        }
        EXPECT_TRUE(found_freqs);
    }
    EXPECT_EQ(trig_node(model, 0)->input_value(0), trig_node(model, 1)->input_value(0));
}

TEST(IncreaseSinCosAnglePrecisionTest, AnglesStayF16WithoutRebuild) {
    auto model = make_angle_table();
    convert_to_f16(model, true);
    EXPECT_EQ(trig_node(model, 0)->get_input_element_type(0), element::f16);
}

TEST(IncreaseSinCosAnglePrecisionTest, SkipsPairWithoutArithmetic) {
    auto model = make_angle_table(false);
    convert_to_f16(model);
    EXPECT_EQ(trig_node(model, 0)->get_input_element_type(0), element::f16);
    EXPECT_EQ(trig_node(model, 1)->get_input_element_type(0), element::f16);
}

TEST(IncreaseSinCosAnglePrecisionTest, SkipsUnpairedSin) {
    auto model = make_angle_table(true, false);
    convert_to_f16(model);
    EXPECT_EQ(trig_node(model, 0)->get_input_element_type(0), element::f16);
}
