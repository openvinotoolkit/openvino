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

// A stream without a MatMul branch: x, y and Add(x, y) are each read by an RMS; with `same_input`, y is x.
std::shared_ptr<ov::Model> add_stream(bool same_input) {
    const auto rms_result = [](const ov::Output<ov::Node>& x) {
        auto gamma = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{hidden_size}, {1.f});
        return std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::internal::RMS>(x, gamma, epsilon));
    };
    const auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, hidden_size});
    const auto y = same_input ? x : std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, hidden_size});
    ov::ResultVector results{rms_result(std::make_shared<ov::op::v1::Add>(x, y)), rms_result(x)};
    ov::ParameterVector parameters{x};
    if (!same_input) {
        results.push_back(rms_result(y));
        parameters.push_back(y);
    }
    return std::make_shared<ov::Model>(results, parameters);
}
}  // namespace

class ScaleDownRMSResidualStreamTest : public TransformationTestsF {
public:
    ScaleDownRMSResidualStreamTest() {
        comparator.enable(FunctionsComparator::CONST_VALUES);
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ScaleDownRMSResidualStream>();
    }
};

TEST_F(ScaleDownRMSResidualStreamTest, Applied) {
    model = residual_stream(false);
    model_ref = residual_stream(true);
}

// On a second run the branches are Multiplies, so the stream is no longer a residual stream.
TEST_F(ScaleDownRMSResidualStreamTest, IsIdempotent) {
    model = residual_stream(false);
    model_ref = residual_stream(true);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

// Scaling x1 would change the model output, and x0 and x2 are scaled only together with it.
TEST_F(ScaleDownRMSResidualStreamTest, StreamIsModelOutput_NotApplied) {
    model = residual_stream(false, {ov::element::f16, false, true});
}

TEST_F(ScaleDownRMSResidualStreamTest, BranchNotMatMul_NotApplied) {
    model = residual_stream(false, {ov::element::f16, true, false});
}

TEST_F(ScaleDownRMSResidualStreamTest, F32_NotApplied) {
    model = residual_stream(false, {ov::element::f32, false, false});
}

// Scaled, a stream without a MatMul branch has the same form, with the Multiplies after x and y as its sources, so
// every run would scale it again. The pass leaves it as it is, also on a second run.
TEST_F(ScaleDownRMSResidualStreamTest, NoMatMulBranch_NotApplied) {
    model = add_stream(false);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

TEST_F(ScaleDownRMSResidualStreamTest, NoMatMulBranchSameInput_NotApplied) {
    model = add_stream(true);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

}  // namespace intel_gpu
}  // namespace test
}  // namespace ov
