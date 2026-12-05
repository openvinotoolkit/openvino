// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <tuple>
#include <vector>
#include <transformations/cpu_opset/arm/pass/convert_reduce_multi_axis.hpp>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_max.hpp"
#include "openvino/op/reduce_min.hpp"
#include "openvino/op/reduce_prod.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/opsets/opset1_decl.hpp"

using namespace testing;
using namespace ov::intel_cpu;

struct ReduceMultiAxisTestParams {
    std::string name;
    std::function<std::shared_ptr<ov::Node>(const ov::Output<ov::Node>&, const ov::Output<ov::Node>&, bool)> makeReduce;
    std::function<void(ov::pass::Manager&)> registerPass;
};

static auto makeReduceMultiAxisParams() {
    return ::testing::Values(
        ReduceMultiAxisTestParams{
            "ReduceMin",
            [](const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& axes, bool keep_dims) {
                return std::make_shared<ov::opset1::ReduceMin>(data, axes, keep_dims);
            },
            [](ov::pass::Manager& m) { m.register_pass<ConvertReduceMin>(); }},
        ReduceMultiAxisTestParams{
            "ReduceMax",
            [](const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& axes, bool keep_dims) {
                return std::make_shared<ov::opset1::ReduceMax>(data, axes, keep_dims);
            },
            [](ov::pass::Manager& m) { m.register_pass<ConvertReduceMax>(); }},
        ReduceMultiAxisTestParams{
            "ReduceSum",
            [](const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& axes, bool keep_dims) {
                return std::make_shared<ov::opset1::ReduceSum>(data, axes, keep_dims);
            },
            [](ov::pass::Manager& m) { m.register_pass<ConvertReduceSum>(); }},
        ReduceMultiAxisTestParams{
            "ReduceProd",
            [](const ov::Output<ov::Node>& data, const ov::Output<ov::Node>& axes, bool keep_dims) {
                return std::make_shared<ov::opset1::ReduceProd>(data, axes, keep_dims);
            },
            [](ov::pass::Manager& m) { m.register_pass<ConvertReduceProd>(); }});
}

// One reduction over `axes` with keep_dims, named "reduce".
static std::shared_ptr<ov::Model> getModel(const ReduceMultiAxisTestParams& params,
                                           ov::element::Type precision,
                                           const ov::PartialShape& shape,
                                           const std::vector<int64_t>& axes) {
    auto param = std::make_shared<ov::opset1::Parameter>(precision, shape);
    auto reductionAxes = ov::opset1::Constant::create(ov::element::i64, ov::Shape{axes.size()}, axes);
    auto reduce = params.makeReduce(param, reductionAxes, true);
    reduce->set_friendly_name("reduce");
    return std::make_shared<ov::Model>(ov::OutputVector{reduce}, ov::ParameterVector{param});
}

// The split: one single-axis reduction with keep_dims per axis, in order, the last keeping the name "reduce".
static std::shared_ptr<ov::Model> getModelRef(const ReduceMultiAxisTestParams& params,
                                              ov::element::Type precision,
                                              const ov::PartialShape& shape,
                                              const std::vector<int64_t>& axes) {
    auto param = std::make_shared<ov::opset1::Parameter>(precision, shape);
    std::shared_ptr<ov::Node> node = param;
    for (auto axis : axes) {
        auto reductionAxis = ov::opset1::Constant::create(ov::element::i64, ov::Shape{}, {axis});
        node = params.makeReduce(node, reductionAxis, true);
    }
    node->set_friendly_name("reduce");
    return std::make_shared<ov::Model>(ov::OutputVector{node}, ov::ParameterVector{param});
}

using ConvertReduceMultiAxisParams = std::tuple<ReduceMultiAxisTestParams, ov::PartialShape>;

class ConvertReduceMultiAxisTest : public TransformationTestsF,
                                   public WithParamInterface<ConvertReduceMultiAxisParams> {
public:
    static std::string getTestCaseName(const TestParamInfo<ConvertReduceMultiAxisParams>& info) {
        const auto& [params, shape] = info.param;
        return params.name + (shape.is_dynamic() ? "_Dynamic" : "_Static");
    }
};

TEST_P(ConvertReduceMultiAxisTest, CompareWithRef) {
    const auto& [params, shape] = GetParam();
    model = getModel(params, ov::element::f32, shape, {0, 1});
    if (shape.is_static()) {
        model_ref = getModelRef(params, ov::element::f32, shape, {0, 1});
    }
    // CONST_VALUES: the axis constants, ATTRIBUTES: keep_dims, NAMES: the last reduction keeps the friendly name
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::NAMES);

    params.registerPass(manager);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests, ConvertReduceMultiAxisTest,
    ::testing::Combine(
        makeReduceMultiAxisParams(),
        ::testing::Values(ov::PartialShape{2, 19, 2, 9}, ov::PartialShape{2, -1, 2, 9})),
    ConvertReduceMultiAxisTest::getTestCaseName);

// The transformation callback decides per node (on AArch64, ReduceSum and ReduceProd: an f16 reduction the f16
// executor takes whole stays whole, see isReduceF16SupportedOperation): true leaves the Reduce whole, false splits
// it as without callback.
using ConvertReduceMultiAxisCallbackParams = std::tuple<ReduceMultiAxisTestParams, bool>;

class ConvertReduceMultiAxisCallbackTest : public TransformationTestsF,
                                           public WithParamInterface<ConvertReduceMultiAxisCallbackParams> {
public:
    static std::string getTestCaseName(const TestParamInfo<ConvertReduceMultiAxisCallbackParams>& info) {
        const auto& [params, skip] = info.param;
        return params.name + (skip ? "_Skipped" : "_Split");
    }
};

TEST_P(ConvertReduceMultiAxisCallbackTest, F16) {
    const auto& params = std::get<0>(GetParam());
    const bool skip = std::get<1>(GetParam());  // capturing a structured binding needs Clang 16 (floor: 14)
    const ov::PartialShape shape{2, 19, 2, 9};
    model = getModel(params, ov::element::f16, shape, {2, 3});
    if (!skip) {
        model_ref = getModelRef(params, ov::element::f16, shape, {2, 3});
    }

    // CONST_VALUES: the axis constants, ATTRIBUTES: keep_dims, NAMES: the last reduction keeps the friendly name
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
    comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    comparator.enable(FunctionsComparator::CmpValues::NAMES);
    params.registerPass(manager);
    manager.get_pass_config()->set_callback<ConvertReduceProd, ConvertReduceMin, ConvertReduceMax, ConvertReduceSum>(
        [skip](const std::shared_ptr<const ov::Node>&) {
            return skip;
        });
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         ConvertReduceMultiAxisCallbackTest,
                         ::testing::Combine(makeReduceMultiAxisParams(), ::testing::Bool()),
                         ConvertReduceMultiAxisCallbackTest::getTestCaseName);
