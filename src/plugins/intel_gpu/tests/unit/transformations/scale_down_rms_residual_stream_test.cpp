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
    bool branch_bias = false;    // the first branch is Add(MatMul, bias), not a MatMul
    bool stream_output = false;  // the first residual Add is also a model output
    size_t layers = 2;
    bool joins_output = false;  // x1 = (x0 + branch) + v, where v is a parameter that an RMS reads and a model output
    size_t scaled_from = 0;     // with `scaled`, x0 .. x(scaled_from - 1) are left as they are
};

// The residual stream of a pre-norm (T5) encoder, with n = options.layers:
//   ids -> Gather(embedding) = x0 -> x(k + 1) = x(k) + MatMul(RMS(x(k)), W), k = 0 .. n - 1 -> RMS(xn) -> Result.
// `scaled` builds the expected model, scaled from x(s) on, s = options.scaled_from: x / 8 after x(s) and after the
// branches of x(s + 1) .. xn, epsilon / 64 in the RMS nodes that read x(s) .. xn.
std::shared_ptr<ov::Model> residual_stream(bool scaled, const StreamOptions& options = {}) {
    const auto type = options.type;
    const auto is_scaled = [&](size_t k) {
        return scaled && k >= options.scaled_from;
    };
    const auto scale_down = [&](const ov::Output<ov::Node>& value) -> ov::Output<ov::Node> {
        return std::make_shared<ov::op::v1::Multiply>(value, ov::op::v0::Constant::create(type, ov::Shape{}, {0.125f}));
    };
    // x(k) as its consumers read it: x(s) is the source of the scaled stream.
    const auto stream_value = [&](const ov::Output<ov::Node>& x, size_t k) -> ov::Output<ov::Node> {
        return scaled && k == options.scaled_from ? scale_down(x) : x;
    };
    const auto rms = [&](const ov::Output<ov::Node>& x, bool scaled_x) {
        auto gamma = ov::op::v0::Constant::create(type, ov::Shape{hidden_size}, {1.f});
        return std::make_shared<ov::op::internal::RMS>(x, gamma, scaled_x ? epsilon / 64 : epsilon);
    };

    auto ids = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1, -1});
    auto embedding = std::make_shared<ov::op::v8::Gather>(ov::op::v0::Constant::create(type, ov::Shape{32, hidden_size}, {1.f}),
                                                          ids,
                                                          ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0}));
    ov::Output<ov::Node> x = stream_value(embedding, 0);
    ov::ResultVector results;
    ov::ParameterVector parameters{ids};
    for (size_t layer = 0; layer < options.layers; ++layer) {
        auto weights = ov::op::v0::Constant::create(type, ov::Shape{hidden_size, hidden_size}, {1.f});
        ov::Output<ov::Node> branch = std::make_shared<ov::op::v0::MatMul>(rms(x, is_scaled(layer)), weights, false, true);
        if (options.branch_bias && layer == 0)
            branch = std::make_shared<ov::op::v1::Add>(branch, ov::op::v0::Constant::create(type, ov::Shape{hidden_size}, {1.f}));
        if (is_scaled(layer))
            branch = scale_down(branch);
        // The residual Adds after the first take the branch first.
        x = layer == 0 ? std::make_shared<ov::op::v1::Add>(x, branch) : std::make_shared<ov::op::v1::Add>(branch, x);
        if (options.stream_output && layer == 0)
            results.push_back(std::make_shared<ov::op::v0::Result>(x));
        if (options.joins_output && layer == 0) {
            auto v = std::make_shared<ov::op::v0::Parameter>(type, ov::PartialShape{-1, -1, hidden_size});
            results.push_back(std::make_shared<ov::op::v0::Result>(v));
            results.push_back(std::make_shared<ov::op::v0::Result>(rms(v, false)));
            parameters.push_back(v);
            x = std::make_shared<ov::op::v1::Add>(x, v);
        }
        x = stream_value(x, layer + 1);
    }
    results.insert(results.begin(), std::make_shared<ov::op::v0::Result>(rms(x, is_scaled(options.layers))));
    return std::make_shared<ov::Model>(results, parameters);
}

std::shared_ptr<ov::op::v0::Result> rms_result(const ov::Output<ov::Node>& x) {
    auto gamma = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{hidden_size}, {1.f});
    return std::make_shared<ov::op::v0::Result>(std::make_shared<ov::op::internal::RMS>(x, gamma, epsilon));
}

// A stream without a MatMul branch: x, y and Add(x, y) are each read by an RMS; with `same_input`, y is x.
std::shared_ptr<ov::Model> add_stream(bool same_input) {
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

// One model with the results and parameters of both.
std::shared_ptr<ov::Model> joined(const std::shared_ptr<ov::Model>& first, const std::shared_ptr<ov::Model>& second) {
    auto results = first->get_results();
    auto parameters = first->get_parameters();
    results.insert(results.end(), second->get_results().begin(), second->get_results().end());
    parameters.insert(parameters.end(), second->get_parameters().begin(), second->get_parameters().end());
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

// On a second run the branches are Multiplies, not MatMuls, so the pass leaves the stream as it is.
TEST_F(ScaleDownRMSResidualStreamTest, IsIdempotent) {
    model = residual_stream(false);
    model_ref = residual_stream(true);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

// Scaling x1 would change the model output, so x1 is left as it is, and so is x0, which it is computed from. The stream
// starts again at x2, which is scaled as a source, and x3 after it is scaled too. A second run changes nothing.
TEST_F(ScaleDownRMSResidualStreamTest, StreamIsModelOutput_ScaledFromNextAdd) {
    StreamOptions options;
    options.stream_output = true;
    options.layers = 3;
    model = residual_stream(false, options);
    options.scaled_from = 2;
    model_ref = residual_stream(true, options);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

// The first branch is not a MatMul, so x1 and x0 are left as they are, and the stream starts again at x2. A second run
// changes nothing.
TEST_F(ScaleDownRMSResidualStreamTest, BranchNotMatMul_ScaledFromNextAdd) {
    StreamOptions options;
    options.branch_bias = true;
    options.layers = 3;
    model = residual_stream(false, options);
    options.scaled_from = 2;
    model_ref = residual_stream(true, options);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

// x1 = (x0 + MatMul(RMS(x0), W)) + v, where v is also a model output. The other input of that Add, x0 + MatMul, is left
// as it is too, and so is x0, which it is computed from, although their stream has a MatMul branch. The stream starts
// again at x1. A second run changes nothing.
TEST_F(ScaleDownRMSResidualStreamTest, AddTakesModelOutput_OtherInputLeft) {
    StreamOptions options;
    options.joins_output = true;
    model = residual_stream(false, options);
    options.scaled_from = 1;
    model_ref = residual_stream(true, options);
    manager.register_pass<ScaleDownRMSResidualStream>();
}

// m, a = m + x, z = a + n, t and y = t + m are each read by an RMS; m and n are MatMul outputs, x and t parameters.
// The Adds of m link all five into one stream, and its branch x is not a MatMul, so none is scaled, also on a second
// run.
TEST_F(ScaleDownRMSResidualStreamTest, StreamsLinkedByValue_NotApplied) {
    const auto parameter = [] {
        return std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, hidden_size});
    };
    const auto hidden = parameter();
    const auto matmul = [&hidden] {
        auto weights = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{hidden_size, hidden_size}, {1.f});
        return std::make_shared<ov::op::v0::MatMul>(hidden, weights, false, true);
    };
    const auto x = parameter();
    const auto t = parameter();
    const auto m = matmul();
    const auto n = matmul();
    const auto a = std::make_shared<ov::op::v1::Add>(m, x);
    const auto z = std::make_shared<ov::op::v1::Add>(a, n);
    const auto y = std::make_shared<ov::op::v1::Add>(t, m);
    model = std::make_shared<ov::Model>(ov::ResultVector{rms_result(m), rms_result(a), rms_result(z), rms_result(t), rms_result(y)},
                                        ov::ParameterVector{hidden, x, t});
    manager.register_pass<ScaleDownRMSResidualStream>();
}

// Each stream needs a MatMul branch of its own: the residual stream is scaled, the stream of add_stream beside it is
// not, also on a second run.
TEST_F(ScaleDownRMSResidualStreamTest, NoMatMulBranchBesideResidualStream) {
    model = joined(residual_stream(false), add_stream(false));
    model_ref = joined(residual_stream(true), add_stream(false));
    manager.register_pass<ScaleDownRMSResidualStream>();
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
