// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_paged_gdn_norm.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/paged_gated_delta_net_gated.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "ov_ops/rms.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov::test::intel_gpu {

namespace {
constexpr int64_t heads = 4;
constexpr int64_t head_size = 16;
constexpr double eps = 1e-5;

struct Inputs {
    ov::ParameterVector params;
    ov::OutputVector args;  // the 13 inputs of PagedGatedDeltaNetGated
    std::shared_ptr<ov::op::v0::Parameter> z;
};

Inputs make_inputs(const ov::PartialShape& z_shape = ov::PartialShape{-1, 1, heads * head_size},
                   ov::element::Type z_type = ov::element::f16,
                   int64_t hs = head_size) {
    Inputs in;
    const auto f16 = ov::element::f16;
    const auto i32 = ov::element::i32;
    auto add_param = [&](ov::element::Type type, const ov::PartialShape& ps) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, ps);
        in.params.push_back(p);
        return p;
    };
    const ov::PartialShape rows{-1, heads, hs};
    in.args = {add_param(f16, rows),
               add_param(f16, rows),
               add_param(f16, rows),
               add_param(f16, ov::PartialShape{-1, heads, hs, hs}),
               add_param(f16, ov::PartialShape{-1, heads}),
               add_param(f16, ov::PartialShape{-1, heads}),
               add_param(i32, ov::PartialShape{-1}),
               add_param(i32, ov::PartialShape{-1}),
               add_param(i32, ov::PartialShape{-1}),
               add_param(i32, ov::PartialShape{-1}),
               add_param(i32, ov::PartialShape{-1}),
               ov::op::v0::Constant::create(f16, ov::Shape{static_cast<size_t>(heads)}, std::vector<float>{0.5F, -0.25F, 1.0F, 0.0F}),
               ov::op::v0::Constant::create(f16, ov::Shape{static_cast<size_t>(heads)}, std::vector<float>{-1.0F, -0.5F, -2.0F, -0.125F})};
    in.z = add_param(z_type, z_shape);
    return in;
}

std::shared_ptr<ov::op::v0::Constant> gamma_const(const ov::Shape& shape = ov::Shape{static_cast<size_t>(head_size)}) {
    return ov::op::v0::Constant::create(ov::element::f16, shape, std::vector<float>(ov::shape_size(shape), 0.75F));
}

std::shared_ptr<ov::Node> reshape_to(const ov::Output<ov::Node>& x, const std::vector<int64_t>& pattern) {
    return std::make_shared<ov::op::v1::Reshape>(x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{pattern.size()}, pattern), false);
}

std::shared_ptr<ov::Node> to_rows(const ov::Output<ov::Node>& x, int64_t hs = head_size) {
    return reshape_to(x, {-1, hs});
}

// The gated norm of the layer: Multiply(RMS(rows of the output, gamma), Sigmoid(rows of z)).
struct NormCase {
    int64_t hs = head_size;
    bool extra_rms_consumer = false;
    ov::Shape gamma_shape{static_cast<size_t>(head_size)};
    ov::PartialShape z_shape{-1, 1, heads * head_size};
    // also the output type of the RMS, so that the Multiply is valid
    ov::element::Type z_type = ov::element::f16;
    int64_t rms_axis = -1;
    bool reshape_before_sigmoid = false;
    // the RMS reads the op's output as [rows, head size] (otherwise the [tokens, heads, head size] output itself)
    bool output_as_rows = true;
    // the gate operand is [rows, 1, head size]: the Multiply broadcasts it against the [rows, head size] norm output
    bool broadcast_gate = false;
};

std::shared_ptr<ov::Model> make_unfused(const NormCase& c = {}) {
    auto in = make_inputs(c.z_shape, c.z_type, c.hs);
    auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(in.args, true, 1e-6F, 1e-6F);
    const auto rows = [&c](const ov::Output<ov::Node>& x) {
        if (c.broadcast_gate) {
            return reshape_to(x, {-1, 1, c.hs});
        }
        return c.output_as_rows ? to_rows(x, c.hs) : reshape_to(x, {-1, heads, c.hs});
    };
    const auto norm_input = c.output_as_rows ? to_rows(gdn, c.hs)->output(0) : gdn->output(0);
    auto rms = std::make_shared<ov::op::internal::RMS>(norm_input, gamma_const(c.gamma_shape), eps, c.z_type, c.rms_axis);
    // the Sigmoid on z itself and then the rows, as the eltwise moved up through the Reshapes leaves it in the model
    std::shared_ptr<ov::Node> gate =
        c.reshape_before_sigmoid ? std::shared_ptr<ov::Node>(std::make_shared<ov::op::v0::Sigmoid>(rows(in.z))) : rows(std::make_shared<ov::op::v0::Sigmoid>(in.z));
    auto mul = std::make_shared<ov::op::v1::Multiply>(rms, gate);
    ov::OutputVector results{mul};
    if (c.extra_rms_consumer) {
        results.push_back(rms);
    }
    return std::make_shared<ov::Model>(results, in.params);
}

// PagedGatedDeltaNetGated with the norm, [-> Reshape to rows of one head]
std::shared_ptr<ov::Model> make_fused(const ov::PartialShape& z_shape = ov::PartialShape{-1, 1, heads * head_size}, bool output_as_rows = true) {
    auto in = make_inputs(z_shape);
    auto args = in.args;
    args.push_back(gamma_const());
    args.push_back(in.z);
    auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, static_cast<float>(eps));
    const auto out = output_as_rows ? to_rows(gdn)->output(0) : gdn->output(0);
    return std::make_shared<ov::Model>(ov::OutputVector{out}, in.params);
}

class FusePagedGatedDeltaNetNormTest : public TransformationTestsF {
public:
    FusePagedGatedDeltaNetNormTest() {
        comparator.enable(FunctionsComparator::ATTRIBUTES);
        comparator.enable(FunctionsComparator::CONST_VALUES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<FusePagedGatedDeltaNetNorm>();
    }
};
}  // namespace

TEST_F(FusePagedGatedDeltaNetNormTest, Fuses) {
    model = make_unfused();
    model_ref = make_fused();
}

// the Reshapes to rows before the Sigmoid
TEST_F(FusePagedGatedDeltaNetNormTest, FusesReshapeBeforeSigmoid) {
    NormCase c;
    c.reshape_before_sigmoid = true;
    model = make_unfused(c);
    model_ref = make_fused();
}

// z of [tokens, heads * head size] (no unit axis) fuses as well
TEST_F(FusePagedGatedDeltaNetNormTest, FusesFlatZ) {
    NormCase c;
    c.z_shape = ov::PartialShape{-1, heads * head_size};
    model = make_unfused(c);
    model_ref = make_fused(c.z_shape);
}

// the norm over the [tokens, heads, head size] output itself, without the Reshape to rows
TEST_F(FusePagedGatedDeltaNetNormTest, FusesOutputWithoutReshape) {
    NormCase c;
    c.output_as_rows = false;
    model = make_unfused(c);
    model_ref = make_fused(c.z_shape, false);
}

// the RMS output is also used elsewhere: it must stay
TEST_F(FusePagedGatedDeltaNetNormTest, RmsUsedElsewhereNotFused) {
    NormCase c;
    c.extra_rms_consumer = true;
    model = make_unfused(c);
}

// gamma is not one value per head element
TEST_F(FusePagedGatedDeltaNetNormTest, ScalarGammaNotFused) {
    NormCase c;
    c.gamma_shape = ov::Shape{1};
    model = make_unfused(c);
}

// z of a different width per token than the op's heads
TEST_F(FusePagedGatedDeltaNetNormTest, NarrowZNotFused) {
    NormCase c;
    c.z_shape = ov::PartialShape{-1, 1, 2 * head_size};
    model = make_unfused(c);
}

// the norm over another axis than the head
TEST_F(FusePagedGatedDeltaNetNormTest, OtherAxisNotFused) {
    NormCase c;
    c.rms_axis = 0;
    model = make_unfused(c);
}

// the Multiply broadcasts the gate: its rows are not the rows of the norm output
TEST_F(FusePagedGatedDeltaNetNormTest, BroadcastGateNotFused) {
    NormCase c;
    c.broadcast_gate = true;
    model = make_unfused(c);
}

// z (and the norm output) in another floating-point type than the op
TEST_F(FusePagedGatedDeltaNetNormTest, OtherGateTypeNotFused) {
    NormCase c;
    c.z_type = ov::element::f32;
    model = make_unfused(c);
}

// a head size the subgroup rows of the norm stage do not cover
TEST_F(FusePagedGatedDeltaNetNormTest, HeadSizeNotMultipleOf16NotFused) {
    NormCase c;
    c.hs = 8;
    c.gamma_shape = ov::Shape{8};
    c.z_shape = ov::PartialShape{-1, 1, heads * 8};
    model = make_unfused(c);
}

TEST(PagedGatedDeltaNetGatedNormValidation, ValidInputs) {
    auto in = make_inputs();
    auto args = in.args;
    args.push_back(gamma_const());
    args.push_back(in.z);
    EXPECT_NO_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, 1e-5F));
}

// the norm adds two inputs
TEST(PagedGatedDeltaNetGatedNormValidation, MissingInputsRejected) {
    auto in = make_inputs();
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(in.args, true, 1e-6F, 1e-6F, true, 1e-5F), ov::NodeValidationFailure);
}

TEST(PagedGatedDeltaNetGatedNormValidation, NarrowZRejected) {
    auto in = make_inputs(ov::PartialShape{-1, 1, head_size});
    auto args = in.args;
    args.push_back(gamma_const());
    args.push_back(in.z);
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, 1e-5F), ov::NodeValidationFailure);
}

TEST(PagedGatedDeltaNetGatedNormValidation, WrongGammaSizeRejected) {
    auto in = make_inputs();
    auto args = in.args;
    args.push_back(gamma_const(ov::Shape{2}));
    args.push_back(in.z);
    EXPECT_THROW((void)std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, 1e-5F), ov::NodeValidationFailure);
}

}  // namespace ov::test::intel_gpu
