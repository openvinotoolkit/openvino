// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/move_paged_causal_conv1d_activation.hpp"

#include <gtest/gtest.h>

#include <memory>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/abs.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/paged_causal_conv1d.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/swish.hpp"
#include "openvino/op/unsqueeze.hpp"

using namespace testing;
using namespace ov::intel_gpu;

namespace ov::test::intel_gpu {

namespace {
constexpr int64_t hidden = 32;
constexpr int64_t window = 4;

struct Conv {
    ov::ParameterVector params;
    std::shared_ptr<ov::Node> conv;
};

Conv make_conv() {
    Conv c;
    const auto f16 = ov::element::f16;
    const auto i32 = ov::element::i32;
    auto add_param = [&](ov::element::Type type, const ov::PartialShape& ps) {
        auto p = std::make_shared<ov::op::v0::Parameter>(type, ps);
        c.params.push_back(p);
        return p;
    };
    auto embeds = add_param(f16, ov::PartialShape{-1, hidden});
    auto state = add_param(f16, ov::PartialShape{-1, hidden, window});
    auto weight = ov::op::v0::Constant::create(f16, ov::Shape{static_cast<size_t>(hidden), 1, static_cast<size_t>(window)}, std::vector<float>{0.5F});
    auto bias = ov::op::v0::Constant::create(f16, ov::Shape{static_cast<size_t>(hidden)}, std::vector<float>{0.25F});
    c.conv = std::make_shared<ov::op::internal::PagedCausalConv1D>(embeds,
                                                                   state,
                                                                   weight,
                                                                   bias,
                                                                   add_param(i32, ov::PartialShape{-1}),
                                                                   add_param(i32, ov::PartialShape{-1}),
                                                                   add_param(i32, ov::PartialShape{-1}),
                                                                   add_param(i32, ov::PartialShape{-1}),
                                                                   add_param(i32, ov::PartialShape{-1}));
    return c;
}

std::shared_ptr<ov::Node> unsqueeze(const ov::Output<ov::Node>& x) {
    return std::make_shared<ov::op::v0::Unsqueeze>(x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}));
}

std::shared_ptr<ov::Node> reshape_insert_unit(const ov::Output<ov::Node>& x) {
    return std::make_shared<ov::op::v1::Reshape>(x, ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, hidden, 1}), true);
}

// Unsqueeze(conv) -> activation, as left by the paged convolution fusion
template <class Act>
std::shared_ptr<ov::Model> make_unmoved(bool extra_mov_consumer = false) {
    auto c = make_conv();
    auto mov = unsqueeze(c.conv);
    ov::OutputVector results{std::make_shared<Act>(mov)};
    if (extra_mov_consumer) {
        results.push_back(std::make_shared<ov::op::v0::Abs>(mov));
    }
    return std::make_shared<ov::Model>(results, c.params);
}

template <class Act>
std::shared_ptr<ov::Model> make_moved() {
    auto c = make_conv();
    return std::make_shared<ov::Model>(ov::OutputVector{unsqueeze(std::make_shared<Act>(c.conv))}, c.params);
}

class MovePagedCausalConv1DActivationUpTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<MovePagedCausalConv1DActivationUp>();
    }
};
}  // namespace

TEST_F(MovePagedCausalConv1DActivationUpTest, Swish) {
    model = make_unmoved<ov::op::v4::Swish>();
    model_ref = make_moved<ov::op::v4::Swish>();
}

TEST_F(MovePagedCausalConv1DActivationUpTest, Sigmoid) {
    model = make_unmoved<ov::op::v0::Sigmoid>();
    model_ref = make_moved<ov::op::v0::Sigmoid>();
}

// the dimension insertion may be a Reshape
TEST_F(MovePagedCausalConv1DActivationUpTest, Reshape) {
    {
        auto c = make_conv();
        model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v4::Swish>(reshape_insert_unit(c.conv))}, c.params);
    }
    {
        auto c = make_conv();
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{reshape_insert_unit(std::make_shared<ov::op::v4::Swish>(c.conv))}, c.params);
    }
    comparator.enable(FunctionsComparator::ATTRIBUTES);
}

// another consumer of the Unsqueeze keeps the activation where it is
TEST_F(MovePagedCausalConv1DActivationUpTest, SharedDataMovementNotMoved) {
    model = make_unmoved<ov::op::v4::Swish>(true);
}

// the convolution output is used elsewhere
TEST_F(MovePagedCausalConv1DActivationUpTest, SharedConvolutionNotMoved) {
    auto c = make_conv();
    auto act = std::make_shared<ov::op::v4::Swish>(unsqueeze(c.conv));
    model = std::make_shared<ov::Model>(ov::OutputVector{act, std::make_shared<ov::op::v0::Abs>(c.conv)}, c.params);
}

// an activation the convolution kernel cannot take as a post-op is not moved
TEST_F(MovePagedCausalConv1DActivationUpTest, OtherOpNotMoved) {
    model = make_unmoved<ov::op::v0::Abs>();
}

// a Swish with a beta input reads more than the convolution output
TEST_F(MovePagedCausalConv1DActivationUpTest, SwishWithBetaNotMoved) {
    auto c = make_conv();
    auto beta = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{}, {1.5F});
    model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v4::Swish>(unsqueeze(c.conv), beta)}, c.params);
}

// a Reshape that regroups the channels is not a dimension insertion
TEST_F(MovePagedCausalConv1DActivationUpTest, RegroupingReshapeNotMoved) {
    auto c = make_conv();
    auto regroup = std::make_shared<ov::op::v1::Reshape>(c.conv,
                                                         ov::op::v0::Constant::create(ov::element::i64, ov::Shape{3}, std::vector<int64_t>{0, 4, hidden / 4}),
                                                         true);
    model = std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v4::Swish>(regroup)}, c.params);
}

}  // namespace ov::test::intel_gpu
