// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/mark_low_bit_gather_matmul.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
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

TEST(MarkLowBitGatherMatmul, RechecksScalePrecisionWhenReusingAGraph) {
    for (const auto weights : {element::u1, element::u2}) {
        const auto model = low_bit_experts(weights, element::f32, {2, 16, 8});
        const auto& info = model->output(0).get_node()->get_input_node_shared_ptr(0)->get_rt_info();
        const auto key = weights == element::u1 ? "gpu_gathermatmul_u1" : "gpu_gathermatmul_t1";
        SCOPED_TRACE(key);
        // Only FP16 inference promises to convert the FP32 scale tensor to the kernel's half layout.
        intel_gpu::MarkLowBitGatherMatmul(false).run_on_model(model);
        EXPECT_EQ(info.count(key), 0u);
        intel_gpu::MarkLowBitGatherMatmul(true).run_on_model(model);
        ASSERT_EQ(info.count(key), 1u);
        intel_gpu::MarkLowBitGatherMatmul(false).run_on_model(model);
        EXPECT_EQ(info.count(key), 0u);
    }
}

TEST(MarkLowBitGatherMatmul, RequiresOneScalePerExpertRowAndGroup) {
    for (const auto weights : {element::u1, element::u2}) {
        const auto key = weights == element::u1 ? "gpu_gathermatmul_u1" : "gpu_gathermatmul_t1";
        SCOPED_TRACE(key);
        for (const Shape& shape : {Shape{2, 16, 8}, Shape{1, 16, 8}, Shape{2, 1, 8}, Shape{2, 16, 16}}) {
            SCOPED_TRACE(testing::PrintToString(shape));
            const auto model = low_bit_experts(weights, element::f16, shape);
            intel_gpu::MarkLowBitGatherMatmul(false).run_on_model(model);
            const auto& info = model->output(0).get_node()->get_input_node_shared_ptr(0)->get_rt_info();
            EXPECT_EQ(info.count(key), shape == Shape({2, 16, 8}) ? 1u : 0u);
        }
    }
}
}  // namespace
