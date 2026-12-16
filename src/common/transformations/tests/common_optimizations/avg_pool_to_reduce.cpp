// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/common_optimizations/avg_pool_to_reduce.hpp"

#include <gtest/gtest.h>

#include <numeric>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/avg_pool.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_mean.hpp"

using namespace testing;
using namespace ov;

namespace {

struct AvgPoolToReduceParams {
    std::string name;
    PartialShape input_shape;
    Shape kernel;
    Strides strides;
    Shape pads_begin;
    Shape pads_end;
    bool exclude_pad;
    op::RoundingType rounding_type;
    bool use_v1;
    element::Type element_type = element::f32;
};

std::shared_ptr<Model> getModel(const AvgPoolToReduceParams& p) {
    const auto data = std::make_shared<op::v0::Parameter>(p.element_type, p.input_shape);
    std::shared_ptr<Node> pool;
    if (p.use_v1) {
        pool = std::make_shared<op::v1::AvgPool>(data,
                                                 p.strides,
                                                 p.pads_begin,
                                                 p.pads_end,
                                                 p.kernel,
                                                 p.exclude_pad,
                                                 p.rounding_type);
    } else {
        pool = std::make_shared<op::v14::AvgPool>(data,
                                                  p.strides,
                                                  p.pads_begin,
                                                  p.pads_end,
                                                  p.kernel,
                                                  p.exclude_pad,
                                                  p.rounding_type);
    }
    return std::make_shared<Model>(pool->outputs(), ParameterVector{data});
}

std::shared_ptr<Model> getModelRef(const AvgPoolToReduceParams& p) {
    const auto data = std::make_shared<op::v0::Parameter>(p.element_type, p.input_shape);
    std::vector<int64_t> axes(p.kernel.size());
    std::iota(axes.begin(), axes.end(), 2);
    const auto axes_const = op::v0::Constant::create(element::i64, Shape{axes.size()}, axes);
    const auto reduce = std::make_shared<op::v1::ReduceMean>(data, axes_const, true);
    return std::make_shared<Model>(reduce->outputs(), ParameterVector{data});
}

class AvgPoolToReduceTest : public TransformationTestsF, public WithParamInterface<AvgPoolToReduceParams> {
public:
    AvgPoolToReduceTest() : TransformationTestsF() {
        comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
        comparator.enable(FunctionsComparator::CmpValues::ATTRIBUTES);
    }

    static std::string getTestCaseName(const TestParamInfo<AvgPoolToReduceParams>& info) {
        return info.param.name;
    }

protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        model = getModel(GetParam());
        manager.register_pass<pass::AvgPoolToReduce>();
    }
};

class AvgPoolToReduceApplied : public AvgPoolToReduceTest {
protected:
    void SetUp() override {
        AvgPoolToReduceTest::SetUp();
        model_ref = getModelRef(GetParam());
    }
};

class AvgPoolToReduceNotApplied : public AvgPoolToReduceTest {};

TEST_P(AvgPoolToReduceApplied, CompareWithRef) {}

TEST_P(AvgPoolToReduceNotApplied, CompareWithRef) {}

constexpr auto CEIL_TORCH = op::RoundingType::CEIL_TORCH;
constexpr auto CEIL = op::RoundingType::CEIL;
constexpr auto FLOOR = op::RoundingType::FLOOR;
using P = AvgPoolToReduceParams;

// Name, input shape, kernel, strides, pads begin, pads end, exclude pad, rounding type, v1 (otherwise v14),
// element type (f32 by default).
INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    AvgPoolToReduceApplied,
    Values(
        // Synthetic IR: a kernel far larger than the input, already padded at the end to fit it.
        P{"HugeKernel", {1, 3, 7, 7}, {1280, 1280}, {1280, 1280}, {0, 0}, {1279, 1279}, true, CEIL_TORCH, false},
        P{"DynamicBatch", {-1, 3, 7, 7}, {9, 9}, {9, 9}, {0, 0}, {8, 8}, true, CEIL_TORCH, false},
        P{"KernelLargerOnOneAxis", {1, 3, 7, 7}, {9, 7}, {9, 7}, {0, 0}, {8, 0}, true, CEIL_TORCH, false},
        P{"Pool1d", {2, 3, 7}, {8}, {8}, {0}, {7}, true, FLOOR, true},
        P{"Pool3d", {1, 2, 3, 3, 3}, {4, 4, 4}, {4, 4, 4}, {0, 0, 0}, {1, 1, 1}, true, FLOOR, true},
        P{"PadsBeginInsideWindow", {1, 3, 7, 7}, {9, 9}, {9, 9}, {1, 1}, {1, 1}, true, FLOOR, true},
        P{"F16Input", {-1, 3, 7, 7}, {9, 9}, {9, 9}, {0, 0}, {8, 8}, true, CEIL_TORCH, false, element::f16},
        P{"BF16Input", {-1, 3, 7, 7}, {9, 9}, {9, 9}, {0, 0}, {8, 8}, true, CEIL_TORCH, false, element::bf16}),
    AvgPoolToReduceTest::getTestCaseName);

INSTANTIATE_TEST_SUITE_P(
    TransformationTests,
    AvgPoolToReduceNotApplied,
    Values(P{"KernelEqualsInput", {1, 3, 7, 7}, {7, 7}, {7, 7}, {0, 0}, {0, 0}, true, FLOOR, true},
           P{"IncludePad", {1, 3, 7, 7}, {8, 8}, {8, 8}, {0, 0}, {1, 1}, false, FLOOR, true},
           P{"DynamicSpatial", {1, 3, -1, -1}, {9, 9}, {9, 9}, {0, 0}, {8, 8}, true, CEIL_TORCH, false},
           P{"MultipleWindows", {1, 3, 7, 7}, {8, 8}, {2, 2}, {0, 0}, {7, 7}, true, CEIL_TORCH, false},
           P{"PadsBeginOutsideWindow", {1, 3, 7, 7}, {9, 9}, {9, 9}, {3, 3}, {0, 0}, true, FLOOR, true},
           // Unlike CEIL_TORCH, CEIL keeps a second window starting in the end padding.
           P{"CeilAddsWindowInPadding", {1, 3, 7, 7}, {9, 9}, {9, 9}, {0, 0}, {8, 8}, true, CEIL, true},
           // ReduceMean would cast the divisor 257 to u8.
           P{"IntegerInput", {-1, 1, 257}, {258}, {258}, {0}, {1}, true, CEIL_TORCH, false, element::u8},
           // ReduceMean has no f64 reference evaluator.
           P{"F64Input", {-1, 3, 7, 7}, {9, 9}, {9, 9}, {0, 0}, {8, 8}, true, CEIL_TORCH, false, element::f64}),
    AvgPoolToReduceTest::getTestCaseName);

TEST_F(TransformationTestsF, AvgPoolToReduceFoldsConstantInput) {
    {
        const auto data = op::v0::Constant::create(element::f32, Shape{1, 1, 3}, {1.0f, 2.0f, 3.0f});
        const auto pool =
            std::make_shared<op::v14::AvgPool>(data, Strides{4}, Shape{0}, Shape{1}, Shape{4}, true, CEIL_TORCH);
        model = std::make_shared<Model>(pool->outputs(), ParameterVector{});
        manager.register_pass<pass::AvgPoolToReduce>();
    }
    {
        const auto mean = op::v0::Constant::create(element::f32, Shape{1, 1, 1}, {2.0f});
        model_ref = std::make_shared<Model>(mean->outputs(), ParameterVector{});
    }
    comparator.enable(FunctionsComparator::CmpValues::CONST_VALUES);
}

}  // namespace
