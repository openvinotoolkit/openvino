// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "transformations/op_conversions/convert_maxpool_downgrade.hpp"

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/max_pool.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/manager.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v8 = ov::op::v8;

TEST_F(TransformationTestsF, ConvertMaxPool8ToMaxPool1) {
    {
        auto data = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
        ov::Strides strides{1}, dilations{1};
        ov::Shape pads_begin{0}, pads_end{0}, kernel{1};
        auto maxpool_8 = std::make_shared<v8::MaxPool>(data, strides, dilations, pads_begin, pads_end, kernel);
        auto result = std::make_shared<v0::Result>(maxpool_8->output(0));
        model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
        manager.register_pass<ov::pass::ConvertMaxPool8ToMaxPool1>();
    }

    {
        auto data = std::make_shared<v0::Parameter>(ov::element::f32, ov::Shape{1, 2, 3});
        ov::Strides strides{1};
        ov::Shape pads_begin{0}, pads_end{0}, kernel{1};
        auto maxpool_1 = std::make_shared<v1::MaxPool>(data, strides, pads_begin, pads_end, kernel);
        auto result = std::make_shared<v0::Result>(maxpool_1->output(0));
        model_ref = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{data});
    }
}

namespace {
using ov::op::PadType;
using ov::op::RoundingType;

struct MaxPoolCase {
    std::string name;
    ov::PartialShape shape;
    ov::Shape pads_begin;
    ov::Shape pads_end;
    ov::Shape expected_end;
    ov::Strides dilations{1, 1};
    ov::Shape kernel{2, 2};
    ov::Strides strides{2, 2};
    PadType auto_pad = PadType::EXPLICIT;
    RoundingType rounding = RoundingType::CEIL_TORCH;
};

template <typename Pool>
std::shared_ptr<ov::Model> create_pool(const MaxPoolCase& test,
                                       const ov::Shape& pads_end,
                                       RoundingType rounding,
                                       PadType auto_pad) {
    const auto input = std::make_shared<v0::Parameter>(ov::element::f32, test.shape);
    const auto pool = std::make_shared<Pool>(input,
                                             test.strides,
                                             test.dilations,
                                             test.pads_begin,
                                             pads_end,
                                             test.kernel,
                                             rounding,
                                             auto_pad,
                                             ov::element::i64,
                                             2);
    pool->set_friendly_name("max_pool");
    return std::make_shared<ov::Model>(pool->outputs(), ov::ParameterVector{input});
}

class MaxPoolDowngrade : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::ConvertMaxPool14ToMaxPool8>();
        comparator.enable(FunctionsComparator::ATTRIBUTES);
    }
};

TEST_F(MaxPoolDowngrade, IgnoreV8) {
    const MaxPoolCase test{"V8", {1, 3, 4, 4}, {1, 1}, {1, 1}, {1, 1}};
    model = create_pool<v8::MaxPool>(test, test.pads_end, RoundingType::CEIL, PadType::EXPLICIT);
}

class ConvertMaxPool14ToMaxPool8 : public MaxPoolDowngrade, public testing::WithParamInterface<MaxPoolCase> {
public:
    static std::string getTestCaseName(const testing::TestParamInfo<MaxPoolCase>& info) {
        return info.param.name;
    }
};

TEST_P(ConvertMaxPool14ToMaxPool8, PreserveValuesAndIndices) {
    const auto& test = GetParam();
    model = create_pool<ov::op::v14::MaxPool>(test, test.pads_end, test.rounding, test.auto_pad);
    const auto rounding = test.rounding == RoundingType::CEIL_TORCH ? RoundingType::FLOOR : test.rounding;
    const auto pad = test.auto_pad == PadType::VALID ? PadType::EXPLICIT : test.auto_pad;
    model_ref = create_pool<v8::MaxPool>(test, test.expected_end, rounding, pad);
    if (test.shape.is_static()) {
        comparator.enable(FunctionsComparator::ACCURACY);
    }
}

const std::vector<MaxPoolCase> max_pool_cases{
    {"Padded", {1, 1, 3, 3}, {1, 1}, {0, 0}, {1, 1}},
    {"Asymmetric", {1, 1, 3, 4}, {1, 0}, {0, 1}, {1, 1}},
    {"StrideLimitsPadding", {1, 1, 5, 5}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, {3, 3}, {2, 2}},
    {"LargeEndPad", {1, 1, 3, 3}, {1, 1}, {2, 3}, {1, 2}},
    {"Dilated", {1, 1, 6, 6}, {3, 3}, {0, 0}, {1, 1}, {4, 4}},
    {"Dynamic", {-1, 3, -1, -1}, {1, 1}, {1, 1}, {1, 2}, {1, 2}},
    {"Valid", {1, 1, 3, 5}, {0, 0}, {0, 0}, {1, 1}, {1, 1}, {2, 2}, {2, 2}, PadType::VALID},
    {"SameLower", {1, 1, -1, -1}, {1, 1}, {0, 0}, {0, 0}, {1, 1}, {2, 2}, {2, 2}, PadType::SAME_LOWER},
    {"Ceil", {1, 3, 4, 4}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, {2, 2}, {2, 2}, PadType::EXPLICIT, RoundingType::CEIL},
    {"Floor", {1, 3, 4, 4}, {1, 1}, {1, 1}, {1, 1}, {1, 1}, {2, 2}, {2, 2}, PadType::EXPLICIT, RoundingType::FLOOR},
};

INSTANTIATE_TEST_SUITE_P(MaxPoolDowngrade,
                         ConvertMaxPool14ToMaxPool8,
                         testing::ValuesIn(max_pool_cases),
                         ConvertMaxPool14ToMaxPool8::getTestCaseName);
}  // namespace
