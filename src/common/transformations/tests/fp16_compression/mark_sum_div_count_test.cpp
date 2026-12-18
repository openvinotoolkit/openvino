// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "transformations/fp16_compression/mark_sum_div_count.hpp"

#include <functional>
#include <limits>
#include <map>
#include <ostream>
#include <string>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/clamp.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/divide.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/maximum.hpp"
#include "openvino/op/minimum.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reduce_sum.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/shape_of.hpp"
#include "openvino/op/unsqueeze.hpp"
#include "transformations/rt_info/disable_precision_conversion.hpp"

namespace v0 = ov::op::v0;
namespace v1 = ov::op::v1;
namespace v3 = ov::op::v3;
namespace v8 = ov::op::v8;

namespace {
// the number of nodes of each type with a floating-point output whose conversion to f16 is disabled (a mark on an
// integer node changes nothing)
std::map<std::string, size_t> f16_disabled_real_ops(const std::shared_ptr<ov::Model>& model) {
    std::map<std::string, size_t> counts;
    for (const auto& node : model->get_ordered_ops()) {
        if (node->get_output_element_type(0).is_real() && ov::is_conversion_disabled(node, ov::element::f16)) {
            counts[node->get_type_name()]++;
        }
    }
    return counts;
}

// sum(hidden * mask, 1) / mask.sum(1, keepdim=True): masked mean pooling without eps (HF ModernBERT). marked builds the
// reference: the sum, the count Convert and the division keep fp32 (the sum can exceed the fp16 range, the product by a
// 0/1 mask cannot), and the residual Adds and the MatMuls keep fp16. type is the floating-point type of the model.
std::shared_ptr<ov::Model> getMaskedMeanPoolingModel(const ov::PartialShape& hidden_shape,
                                                     bool marked,
                                                     const ov::element::Type& type = ov::element::f32) {
    auto hidden = std::make_shared<v0::Parameter>(type, hidden_shape);
    auto residual = std::make_shared<v0::Parameter>(type, hidden_shape);
    auto add_1 = std::make_shared<v1::Add>(hidden, residual);
    auto add_2 = std::make_shared<v1::Add>(add_1, residual);
    auto weights = v0::Constant::create(type, ov::Shape{8, 8}, std::vector<float>(64, 0.5f));
    auto other_branch = std::make_shared<v0::MatMul>(add_2, weights);

    auto mask = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{hidden_shape[0], hidden_shape[1]});
    auto mask_unsqueezed =
        std::make_shared<v0::Unsqueeze>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}));
    auto mask_converted = std::make_shared<v0::Convert>(mask_unsqueezed, type);
    auto masked = std::make_shared<v1::Multiply>(add_2, mask_converted);
    auto sum =
        std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
    auto count = std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
    auto count_converted = std::make_shared<v0::Convert>(count, type);
    auto mean = std::make_shared<v1::Divide>(sum, count_converted);
    auto classifier = std::make_shared<v0::MatMul>(mean, weights);

    if (marked) {
        for (const auto& node : ov::NodeVector{sum, count_converted, mean}) {
            ov::disable_conversion(node, ov::element::f16);
        }
    }
    return std::make_shared<ov::Model>(ov::OutputVector{classifier, other_branch},
                                       ov::ParameterVector{hidden, residual, mask});
}

// The comparison of TransformationTestsF checks that the marks of model_ref are set in model, not the converse: the
// marks model_ref does not expect are checked here. Without model_ref, the reference is the model before the pass,
// so a pattern that must not be marked is checked as well.
class MarkSumDivCountTest : public TransformationTestsF {
public:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::MarkSumDivCount>();
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        if (test_skipped || HasFailure()) {
            return;
        }
        EXPECT_EQ(f16_disabled_real_ops(model), f16_disabled_real_ops(model_ref));
    }
};

class MarkSumDivCountMaskedMeanPoolingTest : public MarkSumDivCountTest,
                                             public ::testing::WithParamInterface<ov::PartialShape> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<ov::PartialShape>& info) {
        return info.param.is_static() ? "static" : "dynamic";
    }
};

// x.sum(1) * c, with c a Constant of the given type, shape and values, read through a Convert to f32 if it is not f32.
// marked builds the reference of a mean: the sum, c, its Convert and the product keep fp32.
std::shared_ptr<ov::Model> getSumTimesConstantModel(const ov::element::Type& type,
                                                    const ov::Shape& shape,
                                                    const std::vector<float>& values,
                                                    bool marked = false) {
    auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto sum =
        std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
    ov::NodeVector factor{v0::Constant::create(type, shape, values)};
    if (type != ov::element::f32) {
        factor.push_back(std::make_shared<v0::Convert>(factor.back(), ov::element::f32));
    }
    auto product = std::make_shared<v1::Multiply>(sum, factor.back());
    if (marked) {
        factor.insert(factor.end(), {sum, product});
        for (const auto& node : factor) {
            ov::disable_conversion(node, ov::element::f16);
        }
    }
    return std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{hidden});
}

// a divisor built from the f32 mask, and the nodes of the divisor the pass marks
struct Divisor {
    ov::Output<ov::Node> output;
    ov::NodeVector marked;
};
using DivisorBuilder = std::function<Divisor(const std::shared_ptr<v0::Parameter>& mask)>;

struct GuardedCountParams {
    std::string name;
    DivisorBuilder divisor;
};

void PrintTo(const GuardedCountParams& params, std::ostream* os) {
    *os << params.name;
}

// sum(hidden * mask, 1) / divisor(mask) with an f32 mask. marked builds the reference: the sum, the marked nodes of the
// divisor and the division keep fp32.
std::shared_ptr<ov::Model> getGuardedCountModel(const DivisorBuilder& build_divisor, bool marked) {
    auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto mask = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 1});
    auto masked = std::make_shared<v1::Multiply>(hidden, mask);
    auto sum = std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
    auto divisor = build_divisor(mask);
    auto mean = std::make_shared<v1::Divide>(sum, divisor.output);
    if (marked) {
        divisor.marked.insert(divisor.marked.end(), {sum, mean});
        for (const auto& node : divisor.marked) {
            ov::disable_conversion(node, ov::element::f16);
        }
    }
    return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask});
}

std::shared_ptr<ov::Node> makeCount(const ov::Output<ov::Node>& mask) {
    return std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
}

std::shared_ptr<ov::Node> makeOne() {
    return v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
}

class MarkSumDivCountGuardedCountTest : public MarkSumDivCountTest,
                                        public ::testing::WithParamInterface<GuardedCountParams> {
public:
    static std::string getTestCaseName(const ::testing::TestParamInfo<GuardedCountParams>& info) {
        return info.param.name;
    }
};

const std::vector<GuardedCountParams> guarded_count_params = {
    // Maximum(1, count): the Constant first
    {"MaximumConstantFirst",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto count = makeCount(mask);
         auto one = makeOne();
         auto guard = std::make_shared<v1::Maximum>(one, count);
         return {guard, {count, one, guard}};
     }},
    // Clamp(count, 1, inf): the bounds are attributes, the count and the Clamp are marked
    {"Clamp",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto count = makeCount(mask);
         auto guard = std::make_shared<v0::Clamp>(count, 1.0, std::numeric_limits<double>::infinity());
         return {guard, {count, guard}};
     }},
    // Minimum(FLT_MAX, Maximum(1, count)): ONNX Clip-11 without max before MOC
    {"MinimumOfMaximum",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto count = makeCount(mask);
         auto one = makeOne();
         auto lower_guard = std::make_shared<v1::Maximum>(one, count);
         auto upper = v0::Constant::create(ov::element::f32, ov::Shape{}, {std::numeric_limits<float>::max()});
         auto guard = std::make_shared<v1::Minimum>(upper, lower_guard);
         return {guard, {count, one, lower_guard, upper, guard}};
     }},
    // Maximum(Convert(ReduceSum_i64), 1): the Convert of the integer count is marked
    {"ConvertedIntegerCount",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto count = makeCount(std::make_shared<v0::Convert>(mask, ov::element::i64));
         auto count_converted = std::make_shared<v0::Convert>(count, ov::element::f32);
         auto one = makeOne();
         auto guard = std::make_shared<v1::Maximum>(count_converted, one);
         return {guard, {count_converted, one, guard}};
     }},
    // Maximum(count, Convert(f16 Constant)): the compressed bound and its Convert are marked
    {"CompressedBound",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto count = makeCount(mask);
         auto one_f16 = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f});
         auto one = std::make_shared<v0::Convert>(one_f16, ov::element::f32);
         auto guard = std::make_shared<v1::Maximum>(count, one);
         return {guard, {count, one_f16, one, guard}};
     }},
    // Minimum(Maximum(count, 1), Convert(f16 Constant)): the compressed upper bound and its Convert are marked
    {"CompressedUpperBound",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto count = makeCount(mask);
         auto one = makeOne();
         auto lower_guard = std::make_shared<v1::Maximum>(count, one);
         auto upper_f16 = v0::Constant::create(ov::element::f16, ov::Shape{}, {65504.0f});
         auto upper = std::make_shared<v0::Convert>(upper_f16, ov::element::f32);
         auto guard = std::make_shared<v1::Minimum>(lower_guard, upper);
         return {guard, {count, one, lower_guard, upper_f16, upper, guard}};
     }},
    // Minimum(Maximum(count, 1), Parameter): a computed upper bound, only the sum and the division are marked
    {"ComputedUpperBoundIsNotMarked",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         auto lower_guard = std::make_shared<v1::Maximum>(makeCount(mask), makeOne());
         return {std::make_shared<v1::Minimum>(lower_guard, mask), {}};
     }},
    // Maximum(Parameter, 1): not a count, only the sum and the division are marked
    {"GuardedParameterIsNotCount",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         return {std::make_shared<v1::Maximum>(mask, makeOne()), {}};
     }},
    // Maximum(count, Parameter): a computed bound, only the sum and the division are marked
    {"ComputedBoundIsNotMarked",
     [](const std::shared_ptr<v0::Parameter>& mask) -> Divisor {
         return {std::make_shared<v1::Maximum>(makeCount(mask), mask), {}};
     }},
};
}  // namespace

TEST_P(MarkSumDivCountMaskedMeanPoolingTest, CompareWithRefs) {
    model = getMaskedMeanPoolingModel(GetParam(), false);
    model_ref = getMaskedMeanPoolingModel(GetParam(), true);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         MarkSumDivCountMaskedMeanPoolingTest,
                         ::testing::Values(ov::PartialShape{2, 16, 8}, ov::PartialShape{-1, -1, 8}),
                         MarkSumDivCountMaskedMeanPoolingTest::getTestCaseName);

TEST_P(MarkSumDivCountGuardedCountTest, CompareWithRefs) {
    model = getGuardedCountModel(GetParam().divisor, false);
    model_ref = getGuardedCountModel(GetParam().divisor, true);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         MarkSumDivCountGuardedCountTest,
                         ::testing::ValuesIn(guarded_count_params),
                         MarkSumDivCountGuardedCountTest::getTestCaseName);

// the masked mean pooling of an f16 model: the sum is not f32, not marked
TEST_F(MarkSumDivCountTest, F16MaskedMeanPoolingIsNotMarked) {
    model = getMaskedMeanPoolingModel(ov::PartialShape{2, 16, 8}, false, ov::element::f16);
}

// the masked mean pooling of a bf16 model: the sum is not f32, not marked
TEST_F(MarkSumDivCountTest, BF16MaskedMeanPoolingIsNotMarked) {
    model = getMaskedMeanPoolingModel(ov::PartialShape{2, 16, 8}, false, ov::element::bf16);
}

// wav2vec2 heads: the integer count is reshaped to [B, 1] before its Convert, which is still marked
TEST_F(MarkSumDivCountTest, ReshapedIntegerCount) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
        auto mask = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{2, -1});
        auto mask_converted = std::make_shared<v0::Convert>(
            std::make_shared<v0::Unsqueeze>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1})),
            ov::element::f32);
        auto masked = std::make_shared<v1::Multiply>(hidden, mask_converted);
        auto sum =
            std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto count =
            std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto target_shape = v0::Constant::create(ov::element::i64, ov::Shape{2}, {-1, 1});
        auto count_reshaped = std::make_shared<v1::Reshape>(count, target_shape, false);
        auto count_converted = std::make_shared<v0::Convert>(count_reshaped, ov::element::f32);
        auto mean = std::make_shared<v1::Divide>(sum, count_converted);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, count_converted, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the divisor is an Unsqueeze of the count Convert, not the Convert: only the sum and the division are marked
TEST_F(MarkSumDivCountTest, UnsqueezedConvertedCount) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
        auto mask = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{2, -1});
        auto mask_converted = std::make_shared<v0::Convert>(
            std::make_shared<v0::Unsqueeze>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1})),
            ov::element::f32);
        auto masked = std::make_shared<v1::Multiply>(hidden, mask_converted);
        auto sum =
            std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto count =
            std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto count_converted = std::make_shared<v0::Convert>(count, ov::element::f32);
        auto unsqueeze_axis = v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1});
        auto count_unsqueezed = std::make_shared<v0::Unsqueeze>(count_converted, unsqueeze_axis);
        auto mean = std::make_shared<v1::Divide>(sum, count_unsqueezed);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x.sum(1) / x.shape[1]: the sum, the Convert of the length to fp32 and the division are marked; the ShapeOf path
// before the Convert is integer, out of the f16 conversion
TEST_F(MarkSumDivCountTest, ShapeOfLengthDivisor) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
        auto sum =
            std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto length = std::make_shared<v8::Gather>(std::make_shared<v3::ShapeOf>(hidden),
                                                   v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}),
                                                   v0::Constant::create(ov::element::i64, ov::Shape{}, {0}));
        auto length_converted = std::make_shared<v0::Convert>(length, ov::element::f32);
        auto mean = std::make_shared<v1::Divide>(sum, length_converted);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, length_converted, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x.sum(1) / L with a static L, after ConvertDivideWithConstant: a Multiply by the Constant 1 / L, which is marked
TEST_F(MarkSumDivCountTest, StaticLengthMultiply) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, 4096, 8});
        auto sum =
            std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto inverse_length = v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f / 4096});
        auto mean = std::make_shared<v1::Multiply>(inverse_length, sum);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, inverse_length, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x.sum(1) / L in an fp16-compressed model: 1 / L is an f16 Constant with its decompression Convert, both marked
TEST_F(MarkSumDivCountTest, StaticLengthMultiplyCompressed) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, 4096, 8});
        auto sum =
            std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto inverse_length_f16 = v0::Constant::create(ov::element::f16, ov::Shape{}, {1.0f / 4096});
        auto inverse_length = std::make_shared<v0::Convert>(inverse_length_f16, ov::element::f32);
        auto mean = std::make_shared<v1::Multiply>(sum, inverse_length);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, inverse_length_f16, inverse_length, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the count clamped with Maximum (count.clamp(min=1)): the sum, the count, the Maximum, its bound and the division are
// marked
TEST_F(MarkSumDivCountTest, MaximumClampedCount) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
        auto mask = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 1});
        auto masked = std::make_shared<v1::Multiply>(hidden, mask);
        auto sum =
            std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto count =
            std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto lower = v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f});
        auto count_clamped = std::make_shared<v1::Maximum>(count, lower);
        auto mean = std::make_shared<v1::Divide>(sum, count_clamped);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, count, lower, count_clamped, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// an input of dynamic rank and axes computed at run time: the sum, the f32 count and the division are marked
TEST_F(MarkSumDivCountTest, DynamicRankRuntimeAxes) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
        auto mask = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape::dynamic());
        auto axes = std::make_shared<v0::Parameter>(ov::element::i64, ov::PartialShape{1});
        auto sum = std::make_shared<v1::ReduceSum>(hidden, axes, true);
        auto count = std::make_shared<v1::ReduceSum>(mask, axes, true);
        auto mean = std::make_shared<v1::Divide>(sum, count);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, count, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask, axes});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the sum and the f32 count are taken over different axes: the sum can still exceed the fp16 range, all three marked
TEST_F(MarkSumDivCountTest, DifferentAxes) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, 16, 8});
        auto mask = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, 16, 8});
        auto sum =
            std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
        auto count =
            std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}), true);
        auto ratio = std::make_shared<v1::Divide>(sum, count);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, count, ratio}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{ratio}, ov::ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// sum(h * mask, 1) / mask.sum(1, keepdim=True) with an f32 0/1 mask: the sum, the f32 count and the division are marked
TEST_F(MarkSumDivCountTest, F32MaskCountIsMarked) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
        auto mask = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1});
        auto mask_unsqueezed =
            std::make_shared<v0::Unsqueeze>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {-1}));
        auto masked = std::make_shared<v1::Multiply>(hidden, mask_unsqueezed);
        auto sum =
            std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto count =
            std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
        auto mean = std::make_shared<v1::Divide>(sum, count);
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, count, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean}, ov::ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// the f32 count is also a model output and feeds an Add: the count is marked, the Add is not (the mark does not spread
// to the other consumers)
TEST_F(MarkSumDivCountTest, F32MaskCountWithOtherConsumers) {
    auto getModel = [](bool marked) {
        auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
        auto mask = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 1});
        auto masked = std::make_shared<v1::Multiply>(hidden, mask);
        auto sum =
            std::make_shared<v1::ReduceSum>(masked, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto count =
            std::make_shared<v1::ReduceSum>(mask, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
        auto mean = std::make_shared<v1::Divide>(sum, count);
        auto count_plus_one =
            std::make_shared<v1::Add>(count, v0::Constant::create(ov::element::f32, ov::Shape{}, {1.0f}));
        if (marked) {
            for (const auto& node : ov::NodeVector{sum, count, mean}) {
                ov::disable_conversion(node, ov::element::f16);
            }
        }
        return std::make_shared<ov::Model>(ov::OutputVector{mean, count, count_plus_one},
                                           ov::ParameterVector{hidden, mask});
    };
    model = getModel(false);
    model_ref = getModel(true);
}

// x / x.sum(1) (a normalization, e.g. in a softmax): the sum is the divisor, not a mean, not marked
TEST_F(MarkSumDivCountTest, DivisionBySumIsNotMarked) {
    auto x = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto sum = std::make_shared<v1::ReduceSum>(x, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), true);
    auto normalized = std::make_shared<v1::Divide>(x, sum);
    model = std::make_shared<ov::Model>(ov::OutputVector{normalized}, ov::ParameterVector{x});
}

// a product of a sum by a tensor computed at run time is not a mean: not marked
TEST_F(MarkSumDivCountTest, MultiplyByTensorIsNotMarked) {
    auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto scale = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, 8});
    auto sum =
        std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {1}), false);
    auto product = std::make_shared<v1::Multiply>(sum, scale);
    model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{hidden, scale});
}

// a sum negated: not marked
TEST_F(MarkSumDivCountTest, NegatedSumIsNotMarked) {
    model = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {-1.0f});
}

// a factor of 1 returns the sum itself, which overflows fp16 whatever the precision of the sum: not marked
TEST_F(MarkSumDivCountTest, UnitFactorIsNotMarked) {
    model = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {1.0f});
}

// a factor above 1 is a scale, not the inverse of a count: not marked
TEST_F(MarkSumDivCountTest, ScaleAboveOneIsNotMarked) {
    model = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {2.0f});
}

// a factor with several values is a per-channel scale, not 1 / L: not marked, although its first value is below 1
TEST_F(MarkSumDivCountTest, MultiValueFactorIsNotMarked) {
    model = getSumTimesConstantModel(ov::element::f32, ov::Shape{2, 1}, {0.5f, 2.0f});
}

// -x.sum(1) / L: a negated mean, marked
TEST_F(MarkSumDivCountTest, NegatedMeanIsMarked) {
    model = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {-1.0f / 4096});
    model_ref = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {-1.0f / 4096}, true);
}

// x.sum(1) * 0: marked, which is harmless: the product is 0 in f32, where in f16 an overflowed sum gives inf * 0 = NaN
TEST_F(MarkSumDivCountTest, ZeroFactorIsMarked) {
    model = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {0.0f});
    model_ref = getSumTimesConstantModel(ov::element::f32, ov::Shape{1}, {0.0f}, true);
}

// a boolean Constant behind a Convert, a type op::util::get_single_value throws for: the pass runs without an
// exception and marks nothing
TEST_F(MarkSumDivCountTest, BooleanFactorIsNotMarked) {
    model = getSumTimesConstantModel(ov::element::boolean, ov::Shape{1}, {1.0f});
}

// as BooleanFactorIsNotMarked with u1
TEST_F(MarkSumDivCountTest, U1FactorIsNotMarked) {
    model = getSumTimesConstantModel(ov::element::u1, ov::Shape{1}, {1.0f});
}

// an empty Constant factor (Shape{0}), broadcast against a sum over the last axis: the pass runs without an exception
// and marks nothing
TEST_F(MarkSumDivCountTest, EmptyFactorIsNotMarked) {
    auto hidden = std::make_shared<v0::Parameter>(ov::element::f32, ov::PartialShape{2, -1, 8});
    auto sum = std::make_shared<v1::ReduceSum>(hidden, v0::Constant::create(ov::element::i64, ov::Shape{1}, {2}), true);
    auto product =
        std::make_shared<v1::Multiply>(sum, v0::Constant::create(ov::element::f32, ov::Shape{0}, std::vector<float>{}));
    model = std::make_shared<ov::Model>(ov::OutputVector{product}, ov::ParameterVector{hidden});
}
