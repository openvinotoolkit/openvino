// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_paged_gdn_gates.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/paged_gated_delta_net_gated.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/paged_gated_delta_net.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/softplus.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov::test::intel_gpu {

namespace {
constexpr int64_t heads = 4;
constexpr int64_t head_size = 16;

struct GdnInputs {
    ov::ParameterVector params;
    ov::OutputVector others;  // q, k, v, state, then the 5 index inputs
    std::shared_ptr<ov::op::v0::Parameter> a;
    std::shared_ptr<ov::op::v0::Parameter> b;
};

GdnInputs make_inputs(const ov::PartialShape& a_shape = ov::PartialShape{-1, 1, heads}, int64_t width = head_size) {
    GdnInputs in;
    const auto f16 = ov::element::f16;
    const auto i32 = ov::element::i32;
    for (const auto& ps : {ov::PartialShape{-1, heads, width},
                           ov::PartialShape{-1, heads, width},
                           ov::PartialShape{-1, heads, width},
                           ov::PartialShape{-1, heads, width, width}}) {
        in.params.push_back(std::make_shared<ov::op::v0::Parameter>(f16, ps));
    }
    in.a = std::make_shared<ov::op::v0::Parameter>(f16, a_shape);
    in.b = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{-1, 1, heads});
    for (size_t i = 0; i < 5; ++i) {
        in.params.push_back(std::make_shared<ov::op::v0::Parameter>(i32, ov::PartialShape{-1}));
    }
    for (const auto& p : in.params) {
        in.others.push_back(p);
    }
    in.params.push_back(in.a);
    in.params.push_back(in.b);
    return in;
}

std::shared_ptr<ov::Node> to_heads(const ov::Output<ov::Node>& x) {
    return std::make_shared<ov::op::v1::Reshape>(x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, heads}), false);
}

ov::OutputVector gdn_args(const GdnInputs& in, const ov::Output<ov::Node>& gate, const ov::Output<ov::Node>& beta) {
    return {in.others[0], in.others[1], in.others[2], in.others[3], gate, beta, in.others[4], in.others[5], in.others[6], in.others[7], in.others[8]};
}

const ov::Shape per_head{static_cast<size_t>(heads)};

std::shared_ptr<ov::op::v0::Constant> bias_const(const ov::Shape& shape = per_head) {
    return ov::op::v0::Constant::create(ov::element::f16, shape, std::vector<float>{0.5F, -0.25F, 1.0F, 0.0F});
}

std::shared_ptr<ov::op::v0::Constant> scale_const(const ov::Shape& shape = per_head) {
    return ov::op::v0::Constant::create(ov::element::f16, shape, std::vector<float>{-1.0F, -0.5F, -2.0F, -0.125F});
}

// gate = Multiply(SoftPlus(Add(a, bias)), scale) and beta = Sigmoid(b), each reshaped to [tokens, heads]
std::shared_ptr<ov::Model> make_unfused(bool extra_gate_consumer = false,
                                        const ov::PartialShape& a_shape = ov::PartialShape{-1, 1, heads},
                                        const ov::Shape& bias_shape = per_head,
                                        const ov::Shape& scale_shape = per_head) {
    auto in = make_inputs(a_shape);
    auto add = std::make_shared<ov::op::v1::Add>(in.a, bias_const(bias_shape));
    auto softplus = std::make_shared<ov::op::v4::SoftPlus>(add);
    auto mul = std::make_shared<ov::op::v1::Multiply>(softplus, scale_const(scale_shape));
    auto sigmoid = std::make_shared<ov::op::v0::Sigmoid>(in.b);
    auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(gdn_args(in, to_heads(mul), to_heads(sigmoid)), true, 1e-6F, 1e-6F);
    ov::OutputVector results{gdn};
    if (extra_gate_consumer) {
        results.push_back(mul);
    }
    return std::make_shared<ov::Model>(results, in.params);
}
}  // namespace

TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates) {
    model = make_unfused();
    {
        auto in = make_inputs();
        auto args = gdn_args(in, to_heads(in.a), to_heads(in.b));
        args.push_back(bias_const());
        args.push_back(scale_const());
        auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{gdn}, in.params);
    }
    manager.register_pass<FusePagedGatedDeltaNetGates>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_PerKeyEqualWidthNotFused) {
    // The last dimension also looks like a head count, but this gate is [tokens, heads, keys].
    auto in = make_inputs({2, heads, heads}, heads);
    auto add = std::make_shared<ov::op::v1::Add>(in.a, bias_const());
    auto softplus = std::make_shared<ov::op::v4::SoftPlus>(add);
    auto gate = std::make_shared<ov::op::v1::Multiply>(softplus, scale_const());
    auto beta = to_heads(std::make_shared<ov::op::v0::Sigmoid>(in.b));
    auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(gdn_args(in, gate, beta), true, 1e-6F, 1e-6F);
    model = std::make_shared<ov::Model>(ov::OutputVector{gdn}, in.params);
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_GateUsedElsewhereNotFused) {
    model = make_unfused(true);
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

// A constant that is one value per head on the last axis fuses whatever leading 1s it has
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_LeadingOnesInConstants) {
    const ov::Shape shape{1, 1, static_cast<size_t>(heads)};
    model = make_unfused(false, ov::PartialShape{-1, 1, heads}, shape, shape);
    {
        auto in = make_inputs();
        auto args = gdn_args(in, to_heads(in.a), to_heads(in.b));
        args.push_back(bias_const(shape));
        args.push_back(scale_const(shape));
        auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F);
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{gdn}, in.params);
    }
    manager.register_pass<FusePagedGatedDeltaNetGates>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
}

// A bias with as many elements as heads but indexed by token (the heads axis is not the last one) is not a per-head bias
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_BiasOnOtherAxisNotFused) {
    model = make_unfused(false, ov::PartialShape{heads, heads}, ov::Shape{static_cast<size_t>(heads), 1});
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_ScaleOnOtherAxisNotFused) {
    model = make_unfused(false, ov::PartialShape{heads, heads}, per_head, ov::Shape{static_cast<size_t>(heads), 1});
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

// The constants broadcast a, whose last axis is not the head count
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_BroadcastedInputNotFused) {
    model = make_unfused(false, ov::PartialShape{-1, 1, 1});
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

// The constants have a higher rank than a, which they would give their rank
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_ConstantsOfHigherRankNotFused) {
    const ov::Shape shape{1, 1, 1, static_cast<size_t>(heads)};
    model = make_unfused(false, ov::PartialShape{-1, heads}, shape, shape);
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

// The constants are read as NumPy-broadcast along the last axis, so another broadcast mode is not fused
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_NonNumpyBroadcastNotFused) {
    {
        auto in = make_inputs();
        const ov::op::AutoBroadcastSpec pdpd(ov::op::AutoBroadcastType::PDPD);
        auto add = std::make_shared<ov::op::v1::Add>(in.a, bias_const(), pdpd);
        auto softplus = std::make_shared<ov::op::v4::SoftPlus>(add);
        auto mul = std::make_shared<ov::op::v1::Multiply>(softplus, scale_const());
        auto sigmoid = std::make_shared<ov::op::v0::Sigmoid>(in.b);
        auto gdn = std::make_shared<ov::op::internal::PagedGatedDeltaNet>(gdn_args(in, to_heads(mul), to_heads(sigmoid)), true, 1e-6F, 1e-6F);
        model = std::make_shared<ov::Model>(ov::OutputVector{gdn}, in.params);
    }
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

static ov::OutputVector gated_args(const GdnInputs& in, const ov::Output<ov::Node>& gate, const ov::Output<ov::Node>& beta) {
    auto args = gdn_args(in, gate, beta);
    args.push_back(bias_const());
    args.push_back(scale_const());
    return args;
}

TEST(PagedGatedDeltaNetGatedValidation, ValidInputs) {
    auto in = make_inputs();
    EXPECT_NO_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(gated_args(in, to_heads(in.a), to_heads(in.b)), true, 1e-6F, 1e-6F));
}

// The raw gate and beta projections are floating-point
TEST(PagedGatedDeltaNetGatedValidation, IntegerGateRejected) {
    auto in = make_inputs();
    auto gate = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, heads});
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(gated_args(in, gate, to_heads(in.b)), true, 1e-6F, 1e-6F),
                 ov::NodeValidationFailure);
}

TEST(PagedGatedDeltaNetGatedValidation, IntegerBetaRejected) {
    auto in = make_inputs();
    auto beta = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, heads});
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(gated_args(in, to_heads(in.a), beta), true, 1e-6F, 1e-6F),
                 ov::NodeValidationFailure);
}

// gate_bias and gate_scale are added to and multiplied with the gate, so they have its type
TEST(PagedGatedDeltaNetGatedValidation, GateBiasOfAnotherTypeRejected) {
    auto in = make_inputs();
    auto args = gdn_args(in, to_heads(in.a), to_heads(in.b));
    args.push_back(ov::op::v0::Constant::create(ov::element::f32, per_head, std::vector<float>{0.5F, -0.25F, 1.0F, 0.0F}));
    args.push_back(scale_const());
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F), ov::NodeValidationFailure);
}

// The index inputs (subsequence begins, block indices, ...) are i32, as for PagedGatedDeltaNet
TEST(PagedGatedDeltaNetGatedValidation, IndexInputOfAnotherTypeRejected) {
    auto in = make_inputs();
    in.others[4] = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{-1});
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(gated_args(in, to_heads(in.a), to_heads(in.b)), true, 1e-6F, 1e-6F),
                 ov::NodeValidationFailure);
}

// A value input of rank 1 has no head axis: it is a validation error, not an out-of-range read
TEST(PagedGatedDeltaNetGatedValidation, ValueWithoutHeadAxisRejected) {
    auto in = make_inputs();
    in.others[2] = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1});
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(gated_args(in, to_heads(in.a), to_heads(in.b)), true, 1e-6F, 1e-6F),
                 ov::NodeValidationFailure);
}

}  // namespace ov::test::intel_gpu
