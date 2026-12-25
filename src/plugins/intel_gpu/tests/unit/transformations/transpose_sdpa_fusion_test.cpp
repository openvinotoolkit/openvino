// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "common_test_utils/ov_test_utils.hpp"

#include "openvino/core/model.hpp"
#include "openvino/op/scaled_dot_product_attention.hpp"
#include "openvino/pass/manager.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/result.hpp"
#include "intel_gpu/op/sdpa.hpp"

#include "plugin/transformations/transpose_fusion.hpp"

#include <memory>

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

TEST_F(TransformationTestsF, TransposeSDPAFusion1) {
    const bool is_causal = true;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(input_a, input_b, input_c, is_causal);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        std::vector<int64_t> order_a = {0, 1, 2, 3};
        std::vector<int64_t> order_b = {0, 1, 2, 3};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, TransformationTestsF) {
    const bool is_causal = true;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_a = std::make_shared<ov::op::v1::Transpose>(input_a, tranpose_a_const);
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(tranpose_a, input_b, input_c, is_causal);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        std::vector<int64_t> order_a = {0, 2, 1, 3};
        std::vector<int64_t> order_b = {0, 1, 2, 3};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, TransposeSDPAFusion3) {
    const bool is_causal = false;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_a = std::make_shared<ov::op::v1::Transpose>(input_a, tranpose_a_const);
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_b_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {1, 2, 0, 3});
        auto tranpose_b = std::make_shared<ov::op::v1::Transpose>(input_b, tranpose_b_const);
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));

        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(tranpose_a, tranpose_b, input_c, is_causal);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        std::vector<int64_t> order_a = {0, 2, 1, 3};
        std::vector<int64_t> order_b = {1, 2, 0, 3};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, TransposeSDPAFusion4) {
    const bool is_causal = false;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_a = std::make_shared<ov::op::v1::Transpose>(input_a, tranpose_a_const);
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_b_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_b = std::make_shared<ov::op::v1::Transpose>(input_b, tranpose_b_const);
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_c_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_c = std::make_shared<ov::op::v1::Transpose>(input_c, tranpose_c_const);

        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(tranpose_a, tranpose_b, tranpose_c, is_causal);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        std::vector<int64_t> order_a = {0, 2, 1, 3};
        std::vector<int64_t> order_b = {0, 2, 1, 3};
        std::vector<int64_t> order_c = {0, 2, 1, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

TEST_F(TransformationTestsF, TransposeSDPAFusion5) {
    const bool is_causal = false;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_a = std::make_shared<ov::op::v1::Transpose>(input_a, tranpose_a_const);
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_b_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto tranpose_b = std::make_shared<ov::op::v1::Transpose>(input_b, tranpose_b_const);
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_c_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {3, 2, 1, 0});
        auto tranpose_c = std::make_shared<ov::op::v1::Transpose>(input_c, tranpose_c_const);

        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(tranpose_a, tranpose_b, tranpose_c, is_causal);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto tranpose_c_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {3, 2, 1, 0});
        auto tranpose_c = std::make_shared<ov::op::v1::Transpose>(input_c, tranpose_c_const);

        // Only the input Transpose that moves head_size is kept
        std::vector<int64_t> order_a = {0, 2, 1, 3};
        std::vector<int64_t> order_b = {0, 2, 1, 3};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, tranpose_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// Existing Q order {0,2,1,3} composes with input Transpose {0,2,1,3} to identity.
TEST_F(TransformationTestsF, TransposeSDPAFusion_QComposed) {
    const bool is_causal = false;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto transpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto transpose_a = std::make_shared<ov::op::v1::Transpose>(input_a, transpose_a_const);
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));

        std::vector<int64_t> order_a = {0, 2, 1, 3};
        std::vector<int64_t> order_b = {0, 1, 2, 3};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{transpose_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));

        std::vector<int64_t> order_a = {0, 1, 2, 3};
        std::vector<int64_t> order_b = {0, 1, 2, 3};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// Existing K order {0,2,3,1} composes with input Transpose {0,2,1,3} to {0,1,3,2}; output order kept.
TEST_F(TransformationTestsF, TransposeSDPAFusion_KComposed) {
    const bool is_causal = false;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto transpose_b_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto transpose_b = std::make_shared<ov::op::v1::Transpose>(input_b, transpose_b_const);
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));

        std::vector<int64_t> order_a = {0, 1, 2, 3};
        std::vector<int64_t> order_b = {0, 2, 3, 1};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 2, 1, 3};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, transpose_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic(4));

        std::vector<int64_t> order_a = {0, 1, 2, 3};
        std::vector<int64_t> order_b = {0, 1, 3, 2};
        std::vector<int64_t> order_c = {0, 1, 2, 3};
        std::vector<int64_t> order_output = {0, 2, 1, 3};
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

class TransposeSDPAFusionPrecisionTest : public TransformationTestsF,
                                         public ::testing::WithParamInterface<ov::element::Type> {};

TEST_P(TransposeSDPAFusionPrecisionTest, AllInputsTransposed) {
    const auto input_type = GetParam();
    const bool is_causal = false;
    {
        auto input_a = std::make_shared<ov::op::v0::Parameter>(input_type, ov::PartialShape::dynamic(4));
        auto transpose_a_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto transpose_a = std::make_shared<ov::op::v1::Transpose>(input_a, transpose_a_const);
        auto input_b = std::make_shared<ov::op::v0::Parameter>(input_type, ov::PartialShape::dynamic(4));
        auto transpose_b_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto transpose_b = std::make_shared<ov::op::v1::Transpose>(input_b, transpose_b_const);
        auto input_c = std::make_shared<ov::op::v0::Parameter>(input_type, ov::PartialShape::dynamic(4));
        auto transpose_c_const = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{4}, {0, 2, 1, 3});
        auto transpose_c = std::make_shared<ov::op::v1::Transpose>(input_c, transpose_c_const);

        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(transpose_a, transpose_b, transpose_c, is_causal);

        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        manager.register_pass<TransposeFusion>();
    }
    {
        std::vector<int64_t> order_a = {0, 2, 1, 3};
        std::vector<int64_t> order_b = {0, 2, 1, 3};
        std::vector<int64_t> order_c = {0, 2, 1, 3};
        std::vector<int64_t> order_output = {0, 1, 2, 3};
        auto input_a = std::make_shared<ov::op::v0::Parameter>(input_type, ov::PartialShape::dynamic(4));
        auto input_b = std::make_shared<ov::op::v0::Parameter>(input_type, ov::PartialShape::dynamic(4));
        auto input_c = std::make_shared<ov::op::v0::Parameter>(input_type, ov::PartialShape::dynamic(4));
        auto sdpa = std::make_shared<ov::intel_gpu::op::SDPA>(ov::OutputVector{input_a, input_b, input_c},
                                                              is_causal,
                                                              order_a,
                                                              order_b,
                                                              order_c,
                                                              order_output,
                                                              ov::element::dynamic);

        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{input_a, input_b, input_c});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

INSTANTIATE_TEST_SUITE_P(TransposeSDPAFusionInputPrecision,
                         TransposeSDPAFusionPrecisionTest,
                         ::testing::ValuesIn(ov::intel_gpu::op::SDPA::get_supported_precisions()),
                         [](const ::testing::TestParamInfo<ov::element::Type>& info) {
                             return info.param.get_type_name();
                         });

namespace {

std::shared_ptr<ov::Node> make_transpose(const ov::Output<ov::Node>& input, const std::vector<int64_t>& order) {
    return std::make_shared<ov::op::v1::Transpose>(input, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{order.size()}, order));
}

std::shared_ptr<ov::op::v0::Parameter> make_param() {
    return std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape::dynamic(4));
}

std::shared_ptr<ov::Node> make_gpu_sdpa(const ov::OutputVector& inputs, const std::vector<int64_t>& order_v) {
    const std::vector<int64_t> order = {0, 1, 2, 3};
    return std::make_shared<ov::intel_gpu::op::SDPA>(inputs, false, order, order, order_v, order, ov::element::dynamic);
}

}  // namespace

// V = Concat(Transpose(a), Transpose(b)): the Transposes are moved after the Concat and fused into the SDPA
TEST_F(TransformationTestsF, TransposeSDPAFusion_ConcatOfTransposes) {
    {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{make_transpose(a, {0, 2, 1, 3}), make_transpose(b, {0, 2, 1, 3})}, 2);
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, false);
        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, a, b});
        manager.register_pass<TransposeFusion>();
    }
    {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{a, b}, 1);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{make_gpu_sdpa({q, k, v}, {0, 2, 1, 3})}, ov::ParameterVector{q, k, a, b});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// Only q/k/v inputs are fused: a Concat of Transposes used as the attention mask is kept
TEST_F(TransformationTestsF, TransposeSDPAFusion_ConcatOfTransposesMaskNotFused) {
    auto make = [](bool converted) {
        auto q = make_param(), k = make_param(), v = make_param(), a = make_param(), b = make_param();
        auto mask = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{make_transpose(a, {0, 2, 1, 3}), make_transpose(b, {0, 2, 1, 3})}, 2);
        std::shared_ptr<ov::Node> sdpa;
        if (converted) {
            sdpa = make_gpu_sdpa({q, k, v, mask}, {0, 1, 2, 3});
        } else {
            sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, mask, false);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, v, a, b});
    };
    model = make(false);
    model_ref = make(true);
    manager.register_pass<TransposeFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// A Transpose that moves head_size can't be fused, so the Concat is kept
TEST_F(TransformationTestsF, TransposeSDPAFusion_ConcatOfTransposesHeadSizeMovedNotFused) {
    auto make = [](bool converted) {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{make_transpose(a, {0, 1, 3, 2}), make_transpose(b, {0, 1, 3, 2})}, 2);
        std::shared_ptr<ov::Node> sdpa;
        if (converted) {
            sdpa = make_gpu_sdpa({q, k, v}, {0, 1, 2, 3});
        } else {
            sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, false);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, a, b});
    };
    model = make(false);
    model_ref = make(true);
    manager.register_pass<TransposeFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// K Transpose moves head_size and is kept; the V Concat of Transposes is still fused
TEST_F(TransformationTestsF, TransposeSDPAFusion_ConcatOfTransposesWithUnfusedK) {
    {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{make_transpose(a, {0, 2, 1, 3}), make_transpose(b, {0, 2, 1, 3})}, 2);
        auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, make_transpose(k, {0, 1, 3, 2}), v, false);
        model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, a, b});
        manager.register_pass<TransposeFusion>();
    }
    {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{a, b}, 1);
        auto sdpa = make_gpu_sdpa({q, make_transpose(k, {0, 1, 3, 2}), v}, {0, 2, 1, 3});
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, a, b});
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
}

// Nothing can be fused: the SDPA is kept as is
TEST_F(TransformationTestsF, TransposeSDPAFusion_OnlyUnfusedTransposeNotFused) {
    auto q = make_param(), k = make_param(), v = make_param();
    auto sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, make_transpose(k, {0, 1, 3, 2}), v, false);
    model = std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, v});
    manager.register_pass<TransposeFusion>();
}

// A Transpose with another consumer stays, so the Concat is kept
TEST_F(TransformationTestsF, TransposeSDPAFusion_ConcatOfTransposesSharedTransposeNotFused) {
    auto make = [](bool converted) {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto transpose_a = make_transpose(a, {0, 2, 1, 3});
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{transpose_a, make_transpose(b, {0, 2, 1, 3})}, 2);
        std::shared_ptr<ov::Node> sdpa;
        if (converted) {
            sdpa = make_gpu_sdpa({q, k, v}, {0, 1, 2, 3});
        } else {
            sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, false);
        }
        auto relu = std::make_shared<ov::op::v0::Relu>(transpose_a);
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa, relu}, ov::ParameterVector{q, k, a, b});
    };
    model = make(false);
    model_ref = make(true);
    manager.register_pass<TransposeFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// An empty order reverses all axes, so it doesn't match the other Transpose and the Concat is kept
TEST_F(TransformationTestsF, TransposeSDPAFusion_ConcatOfTransposesEmptyOrderNotFused) {
    auto make = [](bool converted) {
        auto q = make_param(), k = make_param(), a = make_param(), b = make_param();
        auto v = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{make_transpose(a, {}), make_transpose(b, {0, 2, 1, 3})}, 2);
        std::shared_ptr<ov::Node> sdpa;
        if (converted) {
            sdpa = make_gpu_sdpa({q, k, v}, {0, 1, 2, 3});
        } else {
            sdpa = std::make_shared<ov::op::v13::ScaledDotProductAttention>(q, k, v, false);
        }
        return std::make_shared<ov::Model>(ov::OutputVector{sdpa}, ov::ParameterVector{q, k, a, b});
    };
    model = make(false);
    model_ref = make(true);
    manager.register_pass<TransposeFusion>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
