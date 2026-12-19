// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "plugin/transformations/eliminate_partial_split_concat.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/sigmoid.hpp"
#include "openvino/op/split.hpp"
#include "openvino/op/variadic_split.hpp"
#include "openvino/runtime/core.hpp"
#include "openvino/runtime/exec_model_info.hpp"

namespace ov::test::intel_gpu {
namespace {

using ov::intel_gpu::EliminatePartialSplitConcat;

std::shared_ptr<ov::Node> make_variadic_split(const ov::Output<ov::Node>& data, int64_t axis, const std::vector<int64_t>& lengths) {
    auto axis_c = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    auto lengths_c = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{lengths.size()}, lengths);
    return std::make_shared<ov::op::v1::VariadicSplit>(data, axis_c, lengths_c);
}

std::shared_ptr<ov::Node> make_split(const ov::Output<ov::Node>& data, int64_t axis, size_t num_splits) {
    auto axis_c = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {axis});
    return std::make_shared<ov::op::v1::Split>(data, axis_c, num_splits);
}

std::shared_ptr<ov::Model> make_model(const ov::OutputVector& concat_inputs, int64_t concat_axis, const ov::ParameterVector& params) {
    auto concat = std::make_shared<ov::op::v0::Concat>(concat_inputs, concat_axis);
    concat->set_friendly_name("concat");
    return std::make_shared<ov::Model>(ov::OutputVector{concat}, params);
}

// C2f / C3k2 block: Concat(split.0, split.1, f(split.1)) -> Concat(x, f(split.1)).
std::shared_ptr<ov::Model> getModelC2f() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64, 80, 80});
    auto split = make_variadic_split(x, 1, {32, 32});
    auto branch = std::make_shared<ov::op::v0::Relu>(split->output(1));
    return make_model({split->output(0), split->output(1), branch}, 1, {x});
}

std::shared_ptr<ov::Model> getModelC2fRef() {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{-1, 64, 80, 80});
    auto split = make_variadic_split(x, 1, {32, 32});
    auto branch = std::make_shared<ov::op::v0::Relu>(split->output(1));
    return make_model({x, branch}, 1, {x});
}

// The split run sits between other Concat inputs: Concat(y, split.0, split.1, split.2, f(split.2)).
std::shared_ptr<ov::Model> getModelRunInside(int64_t split_axis, int64_t concat_axis) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 48, 20, 20});
    auto y = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8, 20, 20});
    auto split = make_split(x, split_axis, 3);
    auto branch = std::make_shared<ov::op::v0::Sigmoid>(split->output(2));
    return make_model({y, split->output(0), split->output(1), split->output(2), branch}, concat_axis, {x, y});
}

std::shared_ptr<ov::Model> getModelRunInsideRef(int64_t split_axis, int64_t concat_axis) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 48, 20, 20});
    auto y = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{1, 8, 20, 20});
    auto split = make_split(x, split_axis, 3);
    auto branch = std::make_shared<ov::op::v0::Sigmoid>(split->output(2));
    return make_model({y, x, branch}, concat_axis, {x, y});
}

// Two split runs in one Concat: Concat(a.0, a.1, y, b.0, b.1, b.2) -> Concat(x_a, y, x_b).
std::shared_ptr<ov::Model> getModelTwoRuns() {
    auto x_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, 16, 16});
    auto x_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 48, 16, 16});
    auto y = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 8, 16, 16});
    auto split_a = make_split(x_a, 1, 2);
    auto split_b = make_variadic_split(x_b, 1, {8, 24, 16});
    return make_model({split_a->output(0), split_a->output(1), y, split_b->output(0), split_b->output(1), split_b->output(2)}, 1, {x_a, x_b, y});
}

std::shared_ptr<ov::Model> getModelTwoRunsRef() {
    auto x_a = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 32, 16, 16});
    auto x_b = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 48, 16, 16});
    auto y = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::PartialShape{1, 8, 16, 16});
    return make_model({x_a, y, x_b}, 1, {x_a, x_b, y});
}

}  // namespace

// Every test checks that the rewritten Concat keeps the friendly name of the original one.
class EliminatePartialSplitConcatTest : public TransformationTestsF {
public:
    EliminatePartialSplitConcatTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CmpValues::NAMES);
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<EliminatePartialSplitConcat>();
    }
};

TEST_F(EliminatePartialSplitConcatTest, VariadicSplitPrefix) {
    model = getModelC2f();
    model_ref = getModelC2fRef();
}

TEST_F(EliminatePartialSplitConcatTest, SplitRunInsideConcatNegativeConcatAxis) {
    model = getModelRunInside(1, -3);
    model_ref = getModelRunInsideRef(1, -3);
}

TEST_F(EliminatePartialSplitConcatTest, SplitRunInsideConcatNegativeSplitAxis) {
    model = getModelRunInside(-3, 1);
    model_ref = getModelRunInsideRef(-3, 1);
}

TEST_F(EliminatePartialSplitConcatTest, TwoSplitRunsInOneConcat) {
    model = getModelTwoRuns();
    model_ref = getModelTwoRunsRef();
}

namespace {

// Cases the pass must leave unchanged. All of them build Concat(split.i for i in concat_order[, Relu(split.last)]).
struct DeclineCase {
    std::string name;
    ov::PartialShape shape;
    int64_t split_axis;
    size_t num_splits;
    std::vector<size_t> concat_order;
    int64_t concat_axis;
    bool add_branch;
    bool constant_split_axis;
};

std::shared_ptr<ov::Model> getModelDecline(const DeclineCase& c) {
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, c.shape);
    ov::ParameterVector params{x};
    std::shared_ptr<ov::Node> axis;
    if (c.constant_split_axis) {
        axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {c.split_axis});
    } else {
        auto axis_param = std::make_shared<ov::op::v0::Parameter>(ov::element::i64, ov::PartialShape{});
        params.push_back(axis_param);
        axis = axis_param;
    }
    auto split = std::make_shared<ov::op::v1::Split>(x, axis, c.num_splits);
    ov::OutputVector concat_inputs;
    for (const auto idx : c.concat_order) {
        concat_inputs.push_back(split->output(idx));
    }
    if (c.add_branch) {
        concat_inputs.push_back(std::make_shared<ov::op::v0::Relu>(split->output(c.num_splits - 1)));
    }
    return make_model(concat_inputs, c.concat_axis, params);
}

}  // namespace

class EliminatePartialSplitConcatDeclineTest : public testing::WithParamInterface<DeclineCase>, public EliminatePartialSplitConcatTest {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<DeclineCase>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        EliminatePartialSplitConcatTest::SetUp();
        model = getModelDecline(GetParam());
    }
};

TEST_P(EliminatePartialSplitConcatDeclineTest, ModelUnchanged) {}

const std::vector<DeclineCase> decline_cases = {
    {"OutOfOrder", ov::PartialShape{1, 64, 8, 8}, 1, 2, {1, 0}, 1, true, true},
    {"PartialCoverage", ov::PartialShape{1, 96, 8, 8}, 1, 3, {0, 1}, 1, true, true},
    {"DifferentAxis", ov::PartialShape{1, 64, 8, 8}, 2, 2, {0, 1}, 1, true, true},
    {"DynamicRank", ov::PartialShape::dynamic(), 1, 2, {0, 1}, 1, true, true},
    {"NonConstantSplitAxis", ov::PartialShape{1, 64, 8, 8}, 1, 2, {0, 1}, 1, true, false},
    {"OnlySplitOutputs", ov::PartialShape{1, 64, 8, 8}, 1, 2, {0, 1}, 1, false, true},
};

INSTANTIATE_TEST_SUITE_P(smoke,
                         EliminatePartialSplitConcatDeclineTest,
                         testing::ValuesIn(decline_cases),
                         EliminatePartialSplitConcatDeclineTest::getTestCaseName);

// Runtime check on GPU through the full plugin pipeline: Concat(VS(x)[0], VS(x)[1], Relu(VS(x)[1])) must give
// Concat(x, Relu(x[:, 2:6])) and compile to a 2-input Concat. Static and dynamic batch.
class EliminatePartialSplitConcatRuntimeTest : public ::testing::TestWithParam<ov::PartialShape> {};

TEST_P(EliminatePartialSplitConcatRuntimeTest, MatchesReference) {
    constexpr size_t channels = 6, split_at = 2, spatial = 16;
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, GetParam());
    auto vs = make_variadic_split(x, 1, {static_cast<int64_t>(split_at), static_cast<int64_t>(channels - split_at)});
    auto relu = std::make_shared<ov::op::v0::Relu>(vs->output(1));
    auto model = make_model({vs->output(0), vs->output(1), relu}, 1, {x});

    ov::Core core;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f32));

    size_t concat_inputs = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        const auto type = rt.find(ov::exec_model_info::LAYER_TYPE);
        if (type != rt.end() && type->second.as<std::string>() == "Concat") {
            concat_inputs = op->get_input_size();
        }
    }
    ASSERT_EQ(concat_inputs, 2u);

    auto request = compiled.create_infer_request();
    for (const size_t batch : {size_t{1}, size_t{3}}) {
        if (GetParam()[0].is_static() && GetParam()[0].get_length() != static_cast<int64_t>(batch)) {
            continue;
        }
        ov::Tensor input(ov::element::f32, ov::Shape{batch, channels, 4, 4});
        auto* in = input.data<float>();
        for (size_t i = 0; i < input.get_size(); ++i) {
            in[i] = static_cast<float>(static_cast<int>(i % 13) - 6) * 0.25f;
        }
        request.set_input_tensor(input);
        request.infer();

        const auto output = request.get_output_tensor();
        ASSERT_EQ(output.get_shape(), (ov::Shape{batch, 2 * channels - split_at, 4, 4}));
        const auto* out = output.data<const float>();
        const size_t out_channels = 2 * channels - split_at;
        for (size_t b = 0; b < batch; ++b) {
            for (size_t c = 0; c < out_channels; ++c) {
                const size_t src_c = c < channels ? c : c - channels + split_at;
                for (size_t s = 0; s < spatial; ++s) {
                    const float v = in[(b * channels + src_c) * spatial + s];
                    const float ref = c < channels ? v : std::max(v, 0.f);
                    ASSERT_EQ(out[(b * out_channels + c) * spatial + s], ref) << "b=" << b << " c=" << c << " s=" << s;
                }
            }
        }
    }
}

INSTANTIATE_TEST_SUITE_P(smoke,
                         EliminatePartialSplitConcatRuntimeTest,
                         ::testing::Values(ov::PartialShape{3, 6, 4, 4}, ov::PartialShape{-1, 6, 4, 4}),
                         [](const ::testing::TestParamInfo<ov::PartialShape>& info) {
                             return info.param.is_static() ? std::string("StaticBatch") : std::string("DynamicBatch");
                         });

}  // namespace ov::test::intel_gpu
