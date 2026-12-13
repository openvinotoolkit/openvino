// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/fuse_gated_residual_write_read.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "intel_gpu/op/gated_residual.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov::test::intel_gpu {

namespace {
using GrOp = ov::intel_gpu::op::GatedResidual;
constexpr size_t C = 4;
constexpr size_t D = 64;
constexpr size_t L = 32;

struct GrInputs {
    std::shared_ptr<ov::op::v0::Parameter> residual;
    std::shared_ptr<ov::op::v0::Parameter> y;
    std::shared_ptr<ov::op::v0::Parameter> s;
    ov::OutputVector weights;  // norm weight, W_down, W_up, W_inject
};

std::shared_ptr<ov::op::v0::Constant> f16_const(const ov::Shape& shape, float value) {
    return ov::op::v0::Constant::create(ov::element::f16, shape, std::vector<float>(ov::shape_size(shape), value));
}

GrInputs make_inputs() {
    GrInputs in;
    in.residual = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, C * D});
    in.y = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, D});
    in.s = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, C});
    in.weights = {f16_const({C * D}, 1.0F), f16_const({L, C * D}, 0.01F), f16_const({C * D, L}, 0.02F), f16_const({C, C * D}, 0.03F)};
    return in;
}

ov::OutputVector read_args(const ov::Output<ov::Node>& residual, const GrInputs& in) {
    ov::OutputVector args{residual};
    args.insert(args.end(), in.weights.begin(), in.weights.end());
    return args;
}

std::shared_ptr<GrOp> make_write(const ov::Output<ov::Node>& residual, const GrInputs& in, const char* name) {
    auto write = std::make_shared<GrOp>(ov::OutputVector{residual, in.y, in.s}, GrOp::Mode::WRITE, C, D, 0, 1e-6F, false);
    write->set_friendly_name(name);
    return write;
}

/// WRITE(R, Y, S) -> READ, and R' also feeds the next WRITE
std::shared_ptr<ov::Model> make_unfused(bool write_feeds_read = true) {
    auto in = make_inputs();
    auto write = make_write(in.residual, in, "gr_write");
    auto read = std::make_shared<GrOp>(read_args(write_feeds_read ? write->output(0) : in.residual->output(0), in), GrOp::Mode::READ, C, D, L, 1e-6F, true);
    read->set_friendly_name("gr_read");
    auto next_write = make_write(write, in, "gr_next_write");
    return std::make_shared<ov::Model>(ov::OutputVector{read->output(0), read->output(1), next_write}, ov::ParameterVector{in.residual, in.y, in.s});
}
}  // namespace

TEST_F(TransformationTestsF, FuseGatedResidualWriteRead) {
    model = make_unfused();
    {
        auto in = make_inputs();
        auto args = read_args(in.residual, in);
        args.push_back(in.y);
        args.push_back(in.s);
        auto fused = std::make_shared<GrOp>(args, GrOp::Mode::WRITE_READ, C, D, L, 1e-6F, true);
        fused->set_friendly_name("gr_read");
        auto next_write = make_write(fused->output(2), in, "gr_next_write");
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{fused->output(0), fused->output(1), next_write}, ov::ParameterVector{in.residual, in.y, in.s});
    }
    manager.register_pass<FuseGatedResidualWriteRead>();
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, FuseGatedResidualWriteRead_ReadOfOtherResidualNotFused) {
    model = make_unfused(false);
    manager.register_pass<FuseGatedResidualWriteRead>();
}

}  // namespace ov::test::intel_gpu
