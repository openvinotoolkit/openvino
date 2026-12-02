// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <memory>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/squeeze.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "ov_ops/fully_connected.hpp"
#include "transformations/cpu_opset/common/op/power_static.hpp"
#include "transformations/cpu_opset/common/pass/align_matmul_input_ranks.hpp"
#include "transformations/cpu_opset/common/pass/convert_matmul_to_fc.hpp"
#include "transformations/cpu_opset/common/pass/convert_to_power_static.hpp"
#include "transformations/cpu_opset/common/pass/fc_bias_fusion.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace {

// The source node carries every form: the node-local (f32, f16) one of DisableFP16CompForRopeAngles, and the
// disable_conversion(node, f16) and (f32, bf16) ones set without that pass
void mark_all_forms(const std::shared_ptr<ov::Node>& node) {
    ov::disable_conversion(node, ov::element::f32, ov::element::f16);
    ov::disable_conversion(node, ov::element::f16);
    ov::disable_conversion(node, ov::element::f32, ov::element::bf16);
}

// Only the (f32, f16) form is copied to the nodes that replace it
void mark_node_local(const std::shared_ptr<ov::Node>& node) {
    ov::disable_conversion(node, ov::element::f32, ov::element::f16);
}

ov::DisabledPrecisionMap disabled_conversions_of(const std::shared_ptr<ov::Node>& node) {
    const auto& rt_info = node->get_rt_info();
    const auto it = rt_info.find(ov::DisablePrecisionConversion::get_type_info_static());
    return it == rt_info.end() ? ov::DisabledPrecisionMap{}
                               : it->second.as<ov::DisablePrecisionConversion>().m_disabled_precisions;
}

// The passes that replace a node copy its (f32, f16) mark (not copied by copy_runtime_info) to the nodes that replace
// it, and handle the other forms as without the pass. The comparator checks the attribute key only, so the disabled
// conversions are compared node by node too.
class KeepDisabledConversionsTest : public TransformationTestsF {
public:
    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        const auto ops = model->get_ordered_ops();
        const auto ref_ops = model_ref->get_ordered_ops();
        ASSERT_EQ(ops.size(), ref_ops.size());
        for (size_t i = 0; i < ops.size(); ++i) {
            EXPECT_EQ(disabled_conversions_of(ops[i]), disabled_conversions_of(ref_ops[i])) << ops[i];
        }
    }
};

}  // namespace

// MatMul with constant weights -> FullyConnected, with Transposes of both inputs: (f32, f16) goes to all the computing
// nodes; the disable_conversion(node, f16) form goes to the FullyConnected only, as without the pass.
TEST_F(KeepDisabledConversionsTest, ConvertMatMulToFC) {
    manager.register_pass<ov::intel_cpu::ConvertMatMulToFC>();
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 2}, {1});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights, true, false);
        mark_all_forms(matmul);
        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
    }
    {
        auto make_transpose = [](const std::shared_ptr<ov::Node>& node) {
            auto order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{0, 2, 1});
            auto transpose = std::make_shared<ov::op::v1::Transpose>(node, order);
            mark_node_local(transpose);
            return transpose;
        };
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 2}, {1});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(
            make_transpose(input),
            make_transpose(weights),
            std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}));
        mark_node_local(fc);
        ov::disable_conversion(fc, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// Without the (f32, f16) form, as without the pass: disable_conversion(node, f16) goes to the FullyConnected only, and
// (f32, bf16) is not copied.
TEST_F(KeepDisabledConversionsTest, ConvertMatMulToFCBaselineForms) {
    manager.register_pass<ov::intel_cpu::ConvertMatMulToFC>();
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 2}, {1});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input, weights, true, false);
        ov::disable_conversion(matmul, ov::element::f16);
        ov::disable_conversion(matmul, ov::element::f32, ov::element::bf16);
        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input});
    }
    {
        auto make_transpose = [](const std::shared_ptr<ov::Node>& node) {
            auto order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{3}, std::vector<int32_t>{0, 2, 1});
            return std::make_shared<ov::op::v1::Transpose>(node, order);
        };
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{3, 2, 2});
        auto weights = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 2, 2}, {1});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(
            make_transpose(input),
            make_transpose(weights),
            std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}));
        ov::disable_conversion(fc, ov::element::f16);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// FullyConnected + Add(bias) -> FullyConnected with bias: (f32, f16) only.
TEST_F(KeepDisabledConversionsTest, FullyConnectedBiasFusion) {
    manager.register_pass<ov::intel_cpu::FullyConnectedBiasFusion>();
    const auto weights = [] {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4, 3}, {1});
    };
    const auto bias = [] {
        return ov::op::v0::Constant::create(ov::element::f32, ov::Shape{4}, {2});
    };
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(
            input,
            weights(),
            std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}));
        mark_all_forms(fc);
        auto add = std::make_shared<ov::op::v1::Add>(fc, bias());
        model = std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3});
        auto fc = std::make_shared<ov::op::internal::FullyConnected>(input, weights(), bias());
        mark_node_local(fc);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{input});
    }
}

// MatMul of inputs of different ranks -> Unsqueeze of the lower-rank input and a new MatMul: (f32, f16) only, on both.
TEST_F(KeepDisabledConversionsTest, AlignMatMulInputRanks) {
    manager.register_pass<ov::intel_cpu::AlignMatMulInputRanks>();
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3, 4});
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 5});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input_a, input_b);
        mark_all_forms(matmul);
        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input_a, input_b});
    }
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3, 4});
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4, 5});
        auto unsqueeze =
            std::make_shared<ov::op::v0::Unsqueeze>(input_b,
                                                    ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {0}));
        mark_node_local(unsqueeze);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input_a, unsqueeze);
        mark_node_local(matmul);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input_a, input_b});
    }
}

// MatMul with a 1-D second input -> Unsqueeze of it, a new MatMul and a Squeeze of its output: (f32, f16) only, on all.
TEST_F(KeepDisabledConversionsTest, AlignMatMulInputRanksOneDimensional) {
    manager.register_pass<ov::intel_cpu::AlignMatMulInputRanks>();
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3, 4});
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input_a, input_b);
        mark_all_forms(matmul);
        model = std::make_shared<ov::Model>(ov::OutputVector{matmul}, ov::ParameterVector{input_a, input_b});
    }
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{2, 3, 4});
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{4});
        auto unsqueeze = std::make_shared<ov::op::v0::Unsqueeze>(
            input_b,
            ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, {0, 2}));
        mark_node_local(unsqueeze);
        auto matmul = std::make_shared<ov::op::v0::MatMul>(input_a, unsqueeze);
        mark_node_local(matmul);
        auto squeeze =
            std::make_shared<ov::op::v0::Squeeze>(matmul,
                                                  ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}));
        mark_node_local(squeeze);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{squeeze}, ov::ParameterVector{input_a, input_b});
    }
}

// Multiply by a scalar Constant -> PowerStatic: all the forms, as without the pass (the attribute is re-inserted).
TEST_F(KeepDisabledConversionsTest, ConvertToPowerStatic) {
    manager.register_pass<ov::intel_cpu::ConvertToPowerStatic>();
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto multiply =
            std::make_shared<ov::op::v1::Multiply>(input, ov::op::v0::Constant::create(ov::element::f32, {}, {2.0f}));
        mark_all_forms(multiply);
        model = std::make_shared<ov::Model>(ov::OutputVector{multiply}, ov::ParameterVector{input});
    }
    {
        auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 4});
        auto power = std::make_shared<ov::intel_cpu::PowerStaticNode>(input, 1.0f, 2.0f, 0.0f, ov::element::f32);
        mark_all_forms(power);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{power}, ov::ParameterVector{input});
    }
}
