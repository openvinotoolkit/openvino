// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fold_stray_u1_weights.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/subtract.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "transformations/rt_info/decompression.hpp"
#include "transformations/rt_info/dequantization_node.hpp"
#include "transformations/rt_info/disable_constant_folding.hpp"
#include "transformations/rt_info/keep_const_precision.hpp"

namespace {
using namespace ov;
using op::v0::Constant;
using op::v0::Parameter;

// A dense MatMul on u1 weights. The decompression is protected from folding unless `folds` is set.
Output<Node> dense(const Output<Node>& activations, const std::shared_ptr<Constant>& weights, bool folds) {
    const auto convert = std::make_shared<op::v0::Convert>(weights, element::f16);
    const auto subtract = std::make_shared<op::v1::Subtract>(convert, Constant::create(element::f16, Shape{}, {0.5f}));
    const auto multiply = std::make_shared<op::v1::Multiply>(subtract, Constant::create(element::f16, Shape{}, {2.f}));
    if (!folds) {
        mark_as_decompression(convert);
        disable_constant_folding(convert);
        mark_as_dequantization_node(subtract);
        mark_as_dequantization_node(multiply);
    }
    return std::make_shared<op::v0::MatMul>(activations, multiply, false, true);
}

std::shared_ptr<Constant> binary_weights(bool keep) {
    const auto weights = Constant::create(element::u1, Shape{2, 16, 512}, {0});
    if (keep) {
        enable_keep_const_precision(weights);
    }
    return weights;
}

std::shared_ptr<Model> dense_model(bool folds) {
    const auto activations = std::make_shared<Parameter>(element::f16, Shape{1, 1, 512});
    return std::make_shared<Model>(OutputVector{dense(activations, binary_weights(!folds), folds)}, ParameterVector{activations});
}

class FoldStrayU1WeightsTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<intel_gpu::FoldStrayU1Weights>();
    }

    // The comparator only reports runtime info that is missing from the model, so leftover marks are checked here.
    void TearDown() override {
        TransformationTestsF::TearDown();
        size_t converts = 0;
        const auto check = [&](const std::shared_ptr<Model>& body) {
            for (const auto& node : body->get_ops()) {
                if (ov::is_type<op::v0::Convert>(node)) {
                    ++converts;
                }
                EXPECT_FALSE(is_decompression(node)) << node;
                EXPECT_FALSE(is_dequantization_node(node)) << node;
                EXPECT_FALSE(pass::constant_folding_is_disabled(node)) << node;
                if (node->get_element_type() == element::u1) {
                    EXPECT_EQ(is_keep_const_precision(node), m_weights_stay_u1) << node;
                }
            }
        };
        check(model);
        for (const auto& node : model->get_ops()) {
            if (const auto branch = ov::as_type_ptr<op::v8::If>(node)) {
                check(branch->get_then_body());
                check(branch->get_else_body());
            }
        }
        EXPECT_GT(converts, 0u);
    }

    bool m_weights_stay_u1 = false;
};

TEST_F(FoldStrayU1WeightsTest, DenseWeights) {
    model = dense_model(false);
    model_ref = dense_model(true);
}

TEST_F(FoldStrayU1WeightsTest, DenseWeightsInsideIf) {
    const auto build = [](bool folds) {
        const auto condition = std::make_shared<Parameter>(element::boolean, Shape{});
        const auto activations = std::make_shared<Parameter>(element::f16, Shape{1, 1, 512});
        const auto then_body = dense_model(folds);
        const auto else_body = dense_model(folds);
        const auto branch = std::make_shared<op::v8::If>(condition);
        branch->set_then_body(then_body);
        branch->set_else_body(else_body);
        branch->set_input(activations, then_body->get_parameters()[0], else_body->get_parameters()[0]);
        const auto result = branch->set_output(then_body->get_results()[0], else_body->get_results()[0]);
        return std::make_shared<Model>(OutputVector{result}, ParameterVector{condition, activations});
    };
    model = build(false);
    model_ref = build(true);
}

// The expert keeps the u1 constant while the dense branch on the same constant folds.
TEST_F(FoldStrayU1WeightsTest, WeightsSharedWithExperts) {
    const auto build = [](bool folds) {
        const auto activations = std::make_shared<Parameter>(element::f16, Shape{1, 1, 512});
        const auto weights = binary_weights(true);
        const auto experts = std::make_shared<op::internal::GatherMatmulCompressed>(activations,
                                                                                    weights,
                                                                                    Constant::create(element::i32, Shape{1, 1}, {0}),
                                                                                    Constant::create(element::f16, Shape{}, {0}),
                                                                                    Constant::create(element::f16, Shape{2, 16, 8}, {1}),
                                                                                    Constant::create(element::f16, Shape{}, {0.5f}));
        return std::make_shared<Model>(OutputVector{experts, dense(activations, weights, folds)}, ParameterVector{activations});
    };
    model = build(false);
    model_ref = build(true);
    m_weights_stay_u1 = true;
}
}  // namespace
