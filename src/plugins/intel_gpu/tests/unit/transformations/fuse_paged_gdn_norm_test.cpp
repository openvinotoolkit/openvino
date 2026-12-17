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

Inputs make_inputs(const ov::PartialShape& z_shape = ov::PartialShape{-1, 1, heads * head_size}, ov::element::Type z_type = ov::element::f16) {
    Inputs in;
    const auto f16 = ov::element::f16;
    const auto i32 = ov::element::i32;
    auto add_param = [&](ov::element::Type type, const ov::PartialShape& ps) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, ps);
        in.params.push_back(p);
        return p;
    };
    const ov::PartialShape rows{-1, heads, head_size};
    in.args = {add_param(f16, rows),
               add_param(f16, rows),
               add_param(f16, rows),
               add_param(f16, ov::PartialShape{-1, heads, head_size, head_size}),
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

std::shared_ptr<ov::Node> to_rows(const ov::Output<ov::Node>& x) {
    return std::make_shared<ov::op::v1::Reshape>(x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{2}, std::vector<int64_t>{-1, head_size}), false);
}

// the gated norm of the layer: Multiply(RMS(rows of the output, gamma), Sigmoid(rows of z))
std::shared_ptr<ov::Model> make_unfused(bool extra_rms_consumer = false,
                                        const ov::Shape& gamma_shape = ov::Shape{static_cast<size_t>(head_size)},
                                        const ov::PartialShape& z_shape = ov::PartialShape{-1, 1, heads * head_size},
                                        ov::element::Type z_type = ov::element::f16,
                                        int64_t rms_axis = -1,
                                        bool reshape_before_sigmoid = false) {
    auto in = make_inputs(z_shape, z_type);
    auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(in.args, true, 1e-6F, 1e-6F);
    auto rms = std::make_shared<ov::op::internal::RMS>(to_rows(gdn), gamma_const(gamma_shape), eps, ov::element::f16, rms_axis);
    // the Sigmoid on z itself and then the rows, as the eltwise moved up through the Reshapes leaves it in the model
    std::shared_ptr<ov::Node> gate = reshape_before_sigmoid ? std::shared_ptr<ov::Node>(std::make_shared<ov::op::v0::Sigmoid>(to_rows(in.z)))
                                                            : to_rows(std::make_shared<ov::op::v0::Sigmoid>(in.z));
    auto mul = std::make_shared<ov::op::v1::Multiply>(rms, gate);
    ov::OutputVector results{mul};
    if (extra_rms_consumer) {
        results.push_back(rms);
    }
    return std::make_shared<ov::Model>(results, in.params);
}
}  // namespace

TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm) {
    model = make_unfused();
    {
        auto in = make_inputs();
        auto args = in.args;
        args.push_back(gamma_const());
        args.push_back(in.z);
        auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, static_cast<float>(eps));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{to_rows(gdn)}, in.params);
    }
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    disable_result_friendly_names_check();
}

// the Reshapes to rows before the Sigmoid
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm_ReshapeBeforeSigmoid) {
    model = make_unfused(false, ov::Shape{static_cast<size_t>(head_size)}, ov::PartialShape{-1, 1, heads * head_size}, ov::element::f16, -1, true);
    {
        auto in = make_inputs();
        auto args = in.args;
        args.push_back(gamma_const());
        args.push_back(in.z);
        auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, static_cast<float>(eps));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{to_rows(gdn)}, in.params);
    }
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    disable_result_friendly_names_check();
}

// z of [tokens, heads * head size] (no unit axis) fuses as well
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm_FlatZ) {
    model = make_unfused(false, ov::Shape{static_cast<size_t>(head_size)}, ov::PartialShape{-1, heads * head_size});
    {
        auto in = make_inputs(ov::PartialShape{-1, heads * head_size});
        auto args = in.args;
        args.push_back(gamma_const());
        args.push_back(in.z);
        auto gdn = std::make_shared<ov::intel_gpu::op::PagedGatedDeltaNetGated>(args, true, 1e-6F, 1e-6F, true, static_cast<float>(eps));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{to_rows(gdn)}, in.params);
    }
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    disable_result_friendly_names_check();
}

// the RMS output is also used elsewhere: it must stay
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm_RmsUsedElsewhereNotFused) {
    model = make_unfused(true);
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
}

// gamma is not one value per head element
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm_ScalarGammaNotFused) {
    model = make_unfused(false, ov::Shape{1});
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
}

// z of a different width per token than the op's heads
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm_NarrowZNotFused) {
    model = make_unfused(false, ov::Shape{static_cast<size_t>(head_size)}, ov::PartialShape{-1, 1, 2 * head_size});
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
}

// the norm over another axis than the head
TEST_F(TransformationTestsF, FusePagedGatedDeltaNetNorm_OtherAxisNotFused) {
    model = make_unfused(false, ov::Shape{static_cast<size_t>(head_size)}, ov::PartialShape{-1, 1, heads * head_size}, ov::element::f16, 0);
    manager.register_pass<FusePagedGatedDeltaNetNorm>();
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
