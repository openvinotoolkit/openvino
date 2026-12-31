// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/mark_low_bit_gather_matmul.hpp"

#include <gtest/gtest.h>

#include <memory>
#include <tuple>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/parameter.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"

namespace {
using namespace ov;

std::shared_ptr<Model> low_bit_experts(element::Type weights_type, element::Type scale_type, const Shape& scale_shape) {
    using op::v0::Constant;
    const auto activations = std::make_shared<op::v0::Parameter>(element::f16, Shape{1, 1, 512});
    const auto weights = Constant::create(weights_type, Shape{2, 16, 512}, {0});
    const auto indices = Constant::create(element::i32, Shape{1, 1}, {0});
    const auto bias = Constant::create(element::f16, Shape{}, {0});
    const auto scales = Constant::create(scale_type, scale_shape, {1});
    const auto zp = Constant::create(element::f16, Shape{}, {weights_type == element::u1 ? 0.5f : 1.f});
    const auto gm = std::make_shared<op::internal::GatherMatmulCompressed>(activations, weights, indices, bias, scales, zp);
    return std::make_shared<Model>(OutputVector{gm}, ParameterVector{activations});
}

const char* marker(element::Type weights_type) {
    return weights_type == element::u1 ? "gpu_gathermatmul_u1" : "gpu_gathermatmul_t1";
}

std::shared_ptr<Node> experts(const std::shared_ptr<Model>& model) {
    return model->output(0).get_node()->get_input_node_shared_ptr(0);
}

// The comparator only reports runtime info that is missing from the model, so a stale marker is checked here.
class MarkLowBitGatherMatmulBase : public TransformationTestsF {
protected:
    void TearDown() override {
        TransformationTestsF::TearDown();
        const auto& info = experts(model)->get_rt_info();
        const auto& info_ref = experts(model_ref)->get_rt_info();
        for (const auto key : {"gpu_gathermatmul_u1", "gpu_gathermatmul_t1"}) {
            EXPECT_EQ(info.count(key), info_ref.count(key)) << key;
        }
    }
};

class MarkLowBitGatherMatmulTest : public MarkLowBitGatherMatmulBase, public testing::WithParamInterface<element::Type> {};

TEST_P(MarkLowBitGatherMatmulTest, RechecksScalePrecisionWhenReusingAGraph) {
    const auto key = marker(GetParam());
    model = low_bit_experts(GetParam(), element::f32, {2, 16, 8});
    model_ref = model->clone();
    // Only FP16 inference promises to convert the FP32 scale tensor to the kernel's half layout.
    intel_gpu::MarkLowBitGatherMatmul(false).run_on_model(model);
    EXPECT_EQ(experts(model)->get_rt_info().count(key), 0u);
    intel_gpu::MarkLowBitGatherMatmul(true).run_on_model(model);
    ASSERT_EQ(experts(model)->get_rt_info().count(key), 1u);
    // The last pass has to clear the choice again and leave the original graph.
    manager.register_pass<intel_gpu::MarkLowBitGatherMatmul>(false);
}

TEST_P(MarkLowBitGatherMatmulTest, MarksExpertsInsideIf) {
    using op::v0::Parameter;
    const auto build = [&](bool marked) {
        const auto condition = std::make_shared<Parameter>(element::boolean, Shape{});
        const auto activations = std::make_shared<Parameter>(element::f16, Shape{1, 1, 512});
        const auto then_body = low_bit_experts(GetParam(), element::f16, {2, 16, 8});
        const auto else_body = low_bit_experts(GetParam(), element::f16, {2, 16, 8});
        if (marked) {
            experts(then_body)->get_rt_info()[marker(GetParam())] = true;
            experts(else_body)->get_rt_info()[marker(GetParam())] = true;
        }
        const auto branch = std::make_shared<op::v8::If>(condition);
        branch->set_then_body(then_body);
        branch->set_else_body(else_body);
        branch->set_input(activations, then_body->get_parameters()[0], else_body->get_parameters()[0]);
        const auto result = branch->set_output(then_body->get_results()[0], else_body->get_results()[0]);
        return std::make_shared<Model>(OutputVector{result}, ParameterVector{condition, activations});
    };
    model = build(false);
    model_ref = build(true);
    manager.register_pass<intel_gpu::MarkLowBitGatherMatmul>(false);
}

INSTANTIATE_TEST_SUITE_P(smoke, MarkLowBitGatherMatmulTest, testing::Values(element::u1, element::u2));

class MarkLowBitGatherMatmulScaleTest : public MarkLowBitGatherMatmulBase, public testing::WithParamInterface<std::tuple<element::Type, Shape>> {};

TEST_P(MarkLowBitGatherMatmulScaleTest, RequiresOneScalePerExpertRowAndGroup) {
    const auto& [weights, shape] = GetParam();
    model = low_bit_experts(weights, element::f16, shape);
    model_ref = model->clone();
    if (shape == Shape{2, 16, 8}) {
        experts(model_ref)->get_rt_info()[marker(weights)] = true;
    }
    manager.register_pass<intel_gpu::MarkLowBitGatherMatmul>(false);
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         MarkLowBitGatherMatmulScaleTest,
                         testing::Combine(testing::Values(element::u1, element::u2),
                                          testing::Values(Shape{2, 16, 8}, Shape{1, 16, 8}, Shape{2, 1, 8}, Shape{2, 16, 16})));
}  // namespace
