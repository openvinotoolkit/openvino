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

GdnInputs make_inputs() {
    GdnInputs in;
    const auto f16 = ov::element::f16;
    const auto i32 = ov::element::i32;
    for (const auto& ps : {ov::PartialShape{-1, heads, head_size},
                           ov::PartialShape{-1, heads, head_size},
                           ov::PartialShape{-1, heads, head_size},
                           ov::PartialShape{-1, heads, head_size, head_size}}) {
        in.params.push_back(std::make_shared<ov::op::v0::Parameter>(f16, ps));
    }
    in.a = std::make_shared<ov::op::v0::Parameter>(f16, ov::PartialShape{-1, 1, heads});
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

std::shared_ptr<ov::op::v0::Constant> bias_const() {
    return ov::op::v0::Constant::create(ov::element::f16, ov::Shape{static_cast<size_t>(heads)}, std::vector<float>{0.5F, -0.25F, 1.0F, 0.0F});
}

std::shared_ptr<ov::op::v0::Constant> scale_const() {
    return ov::op::v0::Constant::create(ov::element::f16, ov::Shape{static_cast<size_t>(heads)}, std::vector<float>{-1.0F, -0.5F, -2.0F, -0.125F});
}

// gate = Multiply(SoftPlus(Add(a, bias)), scale) and beta = Sigmoid(b), each reshaped to [tokens, heads]
std::shared_ptr<ov::Model> make_unfused(bool extra_gate_consumer = false) {
    auto in = make_inputs();
    auto add = std::make_shared<ov::op::v1::Add>(in.a, bias_const());
    auto softplus = std::make_shared<ov::op::v4::SoftPlus>(add);
    auto mul = std::make_shared<ov::op::v1::Multiply>(softplus, scale_const());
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

TEST_F(TransformationTestsF, FusePagedGatedDeltaNetGates_GateUsedElsewhereNotFused) {
    model = make_unfused(true);
    manager.register_pass<FusePagedGatedDeltaNetGates>();
}

}  // namespace ov::test::intel_gpu
