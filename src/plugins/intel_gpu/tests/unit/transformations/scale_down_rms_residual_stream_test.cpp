// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/scale_down_rms_residual_stream.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/graph_comparator.hpp"
#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "ov_ops/rms.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov {
namespace test {
namespace intel_gpu {

namespace {
constexpr size_t hidden_size = 16;
// Large enough for the comparator, which checks double attributes only to 1e-5, to see epsilon / 64.
constexpr double epsilon = 0.25;

struct StreamOptions {
    ov::element::Type type = ov::element::f16;
    bool branch_bias = false;    // each branch is Add(MatMul, bias), not a MatMul
    bool stream_output = false;  // the first residual Add is also a model output
};

// The residual stream of a pre-norm (T5) encoder:
//   ids -> Gather(embedding) = x0 -> x(k + 1) = x(k) + MatMul(RMS(x(k)), W), k = 0, 1 -> RMS(x2) -> Result.
// `scaled` builds the expected model: x / 8 after the Gather and after each branch MatMul, epsilon / 64 in each RMS.
std::shared_ptr<ov::Model> residual_stream(bool scaled, const StreamOptions& options = {}) {
    const auto type = options.type;
    const auto scale_down = [&](const ov::Output<ov::Node>& value) -> ov::Output<ov::Node> {
        if (!scaled)
            return value;
        return std::make_shared<ov::op::v1::Multiply>(value, ov::op::v0::Constant::create(type, ov::Shape{}, {0.125f}));
    };
    const auto rms = [&](const ov::Output<ov::Node>& x) {
        auto gamma = ov::op::v0::Constant::create(type, ov::Shape{hidden_size}, {1.f});
        return std::make_shared<ov::op::internal::RMS>(x, gamma, scaled ? epsilon / 64 : epsilon);
    };

    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, -1});
    auto embedding = std::make_shared<ov::op::v8::Gather>(ov::op::v0::Constant::create(type, ov::Shape{32, hidden_size}, {1.f}),
                                                          ids,
                                                          ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0}));
    ov::Output<ov::Node> x = scale_down(embedding);
    ov::ResultVector results;
    for (size_t layer = 0; layer < 2; ++layer) {
        auto weights = ov::op::v0::Constant::create(type, ov::Shape{hidden_size, hidden_size}, {1.f});
        ov::Output<ov::Node> branch = std::make_shared<ov::op::v0::MatMul>(rms(x), weights, false, true);
        if (options.branch_bias)
            branch = std::make_shared<ov::op::v1::Add>(branch, ov::op::v0::Constant::create(type, ov::Shape{hidden_size}, {1.f}));
        branch = scale_down(branch);
        // The second residual Add takes the branch first.
        x = layer == 0 ? std::make_shared<ov::op::v1::Add>(x, branch) : std::make_shared<ov::op::v1::Add>(branch, x);
        if (options.stream_output && layer == 0)
            results.push_back(std::make_shared<ov::op::v0::Result>(x));
    }
    results.insert(results.begin(), std::make_shared<ov::op::v0::Result>(rms(x)));
    return std::make_shared<ov::Model>(results, ov::ParameterVector{ids});
}
}  // namespace

TEST_F(TransformationTestsF, ScaleDownRMSResidualStream) {
    model = residual_stream(false);
    manager.register_pass<ScaleDownRMSResidualStream>();
    model_ref = residual_stream(true);
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// Scaling x1 would change the model output, and x0 and x2 are scaled only together with it.
TEST_F(TransformationTestsF, ScaleDownRMSResidualStream_StreamIsModelOutput_NotApplied) {
    model = residual_stream(false, {ov::element::f16, false, true});
    manager.register_pass<ScaleDownRMSResidualStream>();
    model_ref = residual_stream(false, {ov::element::f16, false, true});
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ScaleDownRMSResidualStream_BranchNotMatMul_NotApplied) {
    model = residual_stream(false, {ov::element::f16, true, false});
    manager.register_pass<ScaleDownRMSResidualStream>();
    model_ref = residual_stream(false, {ov::element::f16, true, false});
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

TEST_F(TransformationTestsF, ScaleDownRMSResidualStream_F32_NotApplied) {
    model = residual_stream(false, {ov::element::f32, false, false});
    manager.register_pass<ScaleDownRMSResidualStream>();
    model_ref = residual_stream(false, {ov::element::f32, false, false});
    comparator.enable(FunctionsComparator::CONST_VALUES);
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
