// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "transformations/fp16_compression/mark_math_before_discontinuous_ops_to_keep_f16_rounding.hpp"

#include <functional>
#include <string>
#include <tuple>
#include <vector>

#include "common_test_utils/ov_test_utils.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/acos.hpp"
#include "openvino/op/acosh.hpp"
#include "openvino/op/asin.hpp"
#include "openvino/op/asinh.hpp"
#include "openvino/op/atan.hpp"
#include "openvino/op/atanh.hpp"
#include "openvino/op/ceiling.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/cos.hpp"
#include "openvino/op/cosh.hpp"
#include "openvino/op/floor.hpp"
#include "openvino/op/floor_mod.hpp"
#include "openvino/op/hard_sigmoid.hpp"
#include "openvino/op/mod.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/round.hpp"
#include "openvino/op/selu.hpp"
#include "openvino/op/sign.hpp"
#include "openvino/op/sin.hpp"
#include "openvino/op/sinh.hpp"
#include "openvino/op/softplus.hpp"
#include "openvino/op/softsign.hpp"
#include "openvino/op/tan.hpp"
#include "transformations/rt_info/keep_f16_rounding.hpp"

namespace {

using NodeBuilder = std::function<std::shared_ptr<ov::Node>(const ov::Output<ov::Node>&)>;

struct ConsumerCase {
    std::string name;
    NodeBuilder build;
};

template <class Op>
NodeBuilder unary() {
    return [](const ov::Output<ov::Node>& in) {
        return std::make_shared<Op>(in);
    };
}

template <class Op>
NodeBuilder with_two_constants(float first, float second) {
    return [=](const ov::Output<ov::Node>& in) {
        return std::make_shared<Op>(in,
                                    ov::op::v0::Constant::create(in.get_element_type(), {}, {first}),
                                    ov::op::v0::Constant::create(in.get_element_type(), {}, {second}));
    };
}

NodeBuilder round(ov::op::v5::Round::RoundMode mode) {
    return [=](const ov::Output<ov::Node>& in) {
        return std::make_shared<ov::op::v5::Round>(in, mode);
    };
}

// Math output is the first input, the second one is a constant.
template <class Op>
NodeBuilder math_first() {
    return [](const ov::Output<ov::Node>& in) {
        return std::make_shared<Op>(in, ov::op::v0::Constant::create(in.get_element_type(), {}, {2.0f}));
    };
}

// Math output is the second input, the first one is a constant.
template <class Op>
NodeBuilder math_second() {
    return [](const ov::Output<ov::Node>& in) {
        return std::make_shared<Op>(ov::op::v0::Constant::create(in.get_element_type(), {}, {2.0f}), in);
    };
}

const std::vector<NodeBuilder> math_builders = {
    unary<ov::op::v0::Cos>(),
    unary<ov::op::v0::Cosh>(),
    unary<ov::op::v0::Sin>(),
    unary<ov::op::v0::Sinh>(),
    unary<ov::op::v0::Acos>(),
    unary<ov::op::v3::Acosh>(),
    unary<ov::op::v0::Asin>(),
    unary<ov::op::v3::Asinh>(),
    unary<ov::op::v0::Atan>(),
    unary<ov::op::v3::Atanh>(),
    unary<ov::op::v0::Tan>(),
    unary<ov::op::v0::Sign>(),
    with_two_constants<ov::op::v0::Selu>(1.67326f, 1.0507f),
    with_two_constants<ov::op::v0::HardSigmoid>(0.2f, 0.5f),
};

const std::vector<ConsumerCase> consumer_cases = {
    {"Floor", unary<ov::op::v0::Floor>()},
    {"Ceiling", unary<ov::op::v0::Ceiling>()},
    {"RoundHalfToEven", round(ov::op::v5::Round::RoundMode::HALF_TO_EVEN)},
    {"RoundHalfAwayFromZero", round(ov::op::v5::Round::RoundMode::HALF_AWAY_FROM_ZERO)},
    {"Sign", unary<ov::op::v0::Sign>()},
    {"ModFirstInput", math_first<ov::op::v1::Mod>()},
    {"ModSecondInput", math_second<ov::op::v1::Mod>()},
    {"FloorModFirstInput", math_first<ov::op::v1::FloorMod>()},
    {"FloorModSecondInput", math_second<ov::op::v1::FloorMod>()},
};

std::string math_name(const NodeBuilder& build_math) {
    auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{1});
    return build_math(input)->get_type_name();
}

// SoftPlus and SoftSign run in the CPU Eltwise node, which does not read the attribute, so they are not marked.
const std::vector<NodeBuilder> non_math_builders = {
    unary<ov::op::v0::Relu>(),
    unary<ov::op::v4::SoftPlus>(),
    unary<ov::op::v9::SoftSign>(),
};

struct Chain {
    std::shared_ptr<ov::Model> model;
    std::shared_ptr<ov::Node> producer;
};

// Parameter -> Producer -> Consumer
Chain make_chain(const NodeBuilder& build_producer, const NodeBuilder& build_consumer, ov::element::Type type) {
    auto input = std::make_shared<ov::op::v0::Parameter>(type, ov::Shape{1});
    auto producer = build_producer(input);
    auto consumer = build_consumer(producer);
    return {std::make_shared<ov::Model>(ov::OutputVector{consumer}, ov::ParameterVector{input}), producer};
}

class KeepF16RoundingMarkerTest : public TransformationTestsF {
protected:
    void SetUp() override {
        TransformationTestsF::SetUp();
        manager.register_pass<ov::pass::MarkMathBeforeDiscontinuousOpsToKeepF16Rounding>();
    }

    // The reference is the same graph, with the producer marked when `marked` is set.
    void build(const NodeBuilder& build_producer,
               const NodeBuilder& build_consumer,
               bool marked,
               ov::element::Type type = ov::element::f16) {
        auto chain = make_chain(build_producer, build_consumer, type);
        model = chain.model;
        expected_marked = marked ? chain.producer : nullptr;
        auto ref = make_chain(build_producer, build_consumer, type);
        if (marked) {
            ov::mark_keep_f16_rounding(ref.producer);
        }
        model_ref = ref.model;
    }

    void TearDown() override {
        TransformationTestsF::TearDown();
        // RUNTIME_KEYS only checks the keys of the reference, so an extra marker would pass unnoticed.
        for (const auto& node : model->get_ops()) {
            EXPECT_EQ(ov::is_keep_f16_rounding(node), node == expected_marked) << node->get_friendly_name();
        }
    }

    std::shared_ptr<ov::Node> expected_marked;
};

using MathAndConsumer = std::tuple<NodeBuilder, ConsumerCase>;

class MathFeedingDiscontinuousOpTest : public KeepF16RoundingMarkerTest,
                                       public testing::WithParamInterface<MathAndConsumer> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<MathAndConsumer>& obj) {
        const auto& [build_math, consumer] = obj.param;
        return math_name(build_math) + "_" + consumer.name;
    }
};

TEST_P(MathFeedingDiscontinuousOpTest, F16MathIsMarked) {
    const auto& [build_math, consumer] = GetParam();
    build(build_math, consumer.build, true);
}

TEST_P(MathFeedingDiscontinuousOpTest, F32MathIsNotMarked) {
    const auto& [build_math, consumer] = GetParam();
    build(build_math, consumer.build, false, ov::element::f32);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         MathFeedingDiscontinuousOpTest,
                         testing::Combine(testing::ValuesIn(math_builders), testing::ValuesIn(consumer_cases)),
                         MathFeedingDiscontinuousOpTest::get_test_case_name);

class MathNotFeedingDiscontinuousOpTest : public KeepF16RoundingMarkerTest,
                                          public testing::WithParamInterface<NodeBuilder> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<NodeBuilder>& obj) {
        return math_name(obj.param);
    }
};

TEST_P(MathNotFeedingDiscontinuousOpTest, MathIsNotMarked) {
    build(GetParam(), unary<ov::op::v0::Relu>(), false);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         MathNotFeedingDiscontinuousOpTest,
                         testing::ValuesIn(math_builders),
                         MathNotFeedingDiscontinuousOpTest::get_test_case_name);

using ProducerAndConsumer = std::tuple<NodeBuilder, ConsumerCase>;

class NonMathFeedingDiscontinuousOpTest : public KeepF16RoundingMarkerTest,
                                          public testing::WithParamInterface<ProducerAndConsumer> {
public:
    static std::string get_test_case_name(const testing::TestParamInfo<ProducerAndConsumer>& obj) {
        const auto& [build_producer, consumer] = obj.param;
        return math_name(build_producer) + "_" + consumer.name;
    }
};

TEST_P(NonMathFeedingDiscontinuousOpTest, ProducerIsNotMarked) {
    const auto& [build_producer, consumer] = GetParam();
    build(build_producer, consumer.build, false);
}

INSTANTIATE_TEST_SUITE_P(TransformationTests,
                         NonMathFeedingDiscontinuousOpTest,
                         testing::Combine(testing::ValuesIn(non_math_builders), testing::ValuesIn(consumer_cases)),
                         NonMathFeedingDiscontinuousOpTest::get_test_case_name);

}  // namespace
