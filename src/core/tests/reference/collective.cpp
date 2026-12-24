// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <vector>

#include "common_test_utils/ov_tensor_utils.hpp"
#include "common_test_utils/test_assertions.hpp"
#include "openvino/core/type/float16.hpp"
#include "openvino/op/collective_all_reduce.hpp"
#include "openvino/op/collective_gather.hpp"
#include "openvino/op/parameter.hpp"

namespace ov::test {
namespace {

using op::internal::CollectiveAllReduce;
using op::internal::CollectiveGather;
using op::internal::ReduceOp;
using op::util::CollectiveRendezvous;
using op::util::MPCollectiveBase;
using testing::HasSubstr;

/// The other ranks have already arrived, with `inputs`.
class Arrived : public CollectiveRendezvous {
public:
    explicit Arrived(TensorVector inputs) : m_inputs(std::move(inputs)) {}

    void meet(const MPCollectiveBase& collective, const Tensor& input, const Compute& compute) override {
        auto inputs = m_inputs;
        inputs.at(collective.get_group_rank()) = input;
        compute(inputs);
    }

private:
    TensorVector m_inputs;
};

EvaluationContext arrived(const TensorVector& inputs) {
    const std::shared_ptr<CollectiveRendezvous> rendezvous = std::make_shared<Arrived>(inputs);
    return {{CollectiveRendezvous::context_key, rendezvous}};
}

template <class T>
std::vector<T> values_of(const Tensor& tensor) {
    const auto* data = tensor.data<const T>();
    return {data, data + tensor.get_size()};
}

std::shared_ptr<CollectiveAllReduce> make_all_reduce(const element::Type& type, uint32_t rank, uint32_t size) {
    const auto input = std::make_shared<op::v0::Parameter>(type, Shape{2});
    return std::make_shared<CollectiveAllReduce>(input, rank, size, 0, 1, ReduceOp::SUM);
}

std::shared_ptr<CollectiveGather> make_gather(uint32_t rank, uint32_t size) {
    const auto input = std::make_shared<op::v0::Parameter>(element::i32, Shape{2, 2});
    return std::make_shared<CollectiveGather>(input, rank, size, 0, 1, -1);
}

TensorVector gather_inputs() {
    TensorVector inputs;
    for (int32_t rank = 0; rank < 3; ++rank) {
        const auto first = 10 * rank;
        inputs.push_back(utils::create_tensor<int32_t>(element::i32, {2, 2}, {first, first + 1, first + 2, first + 3}));
    }
    return inputs;
}

TEST(CollectiveReferenceTest, AllReduceAddsInRankOrder) {
    // In another order the second sum would be 1.
    const TensorVector inputs{utils::create_tensor<float>(element::f32, {2}, {1.0f, 1e8f}),
                              utils::create_tensor<float>(element::f32, {2}, {2.0f, 1.0f}),
                              utils::create_tensor<float>(element::f32, {2}, {3.0f, -1e8f})};
    for (uint32_t rank = 0; rank < 3; ++rank) {
        TensorVector outputs{Tensor(element::f32, {2})};
        ASSERT_TRUE(make_all_reduce(element::f32, rank, 3)->evaluate(outputs, {inputs[rank]}, arrived(inputs)));
        EXPECT_EQ(values_of<float>(outputs[0]), (std::vector<float>{6.0f, 0.0f})) << "rank " << rank;
    }
}

TEST(CollectiveReferenceTest, AllReduceAddsHalfPrecisionInF32) {
    // In f16, 2048 + 1 rounds back to 2048, and so would the sum; in f32 it is 2050, which f16 holds.
    const TensorVector inputs{utils::create_tensor<float16>(element::f16, {2}, {float16(2048.0f), float16(1.0f)}),
                              utils::create_tensor<float16>(element::f16, {2}, {float16(1.0f), float16(1.0f)}),
                              utils::create_tensor<float16>(element::f16, {2}, {float16(1.0f), float16(1.0f)})};
    TensorVector outputs{Tensor(element::f16, {2})};
    ASSERT_TRUE(make_all_reduce(element::f16, 0, 3)->evaluate(outputs, {inputs[0]}, arrived(inputs)));
    EXPECT_EQ(values_of<float16>(outputs[0]), (std::vector<float16>{float16(2050.0f), float16(3.0f)}));
}

TEST(CollectiveReferenceTest, GatherConcatenatesTheRanksOnRankZero) {
    const auto inputs = gather_inputs();
    const auto gather = make_gather(0, 3);
    TensorVector outputs{Tensor(element::i32, gather->get_output_shape(0))};
    ASSERT_TRUE(gather->evaluate(outputs, {inputs[0]}, arrived(inputs)));
    EXPECT_EQ(outputs[0].get_shape(), (Shape{2, 6}));
    EXPECT_EQ(values_of<int32_t>(outputs[0]), (std::vector<int32_t>{0, 1, 10, 11, 20, 21, 2, 3, 12, 13, 22, 23}));
}

TEST(CollectiveReferenceTest, GatherGivesTheOtherRanksTheirInput) {
    const auto inputs = gather_inputs();
    const auto gather = make_gather(2, 3);
    TensorVector outputs{Tensor(element::i32, gather->get_output_shape(0))};
    ASSERT_TRUE(gather->evaluate(outputs, {inputs[2]}, arrived(inputs)));
    EXPECT_EQ(outputs[0].get_shape(), (Shape{2, 2}));
    EXPECT_EQ(values_of<int32_t>(outputs[0]), values_of<int32_t>(inputs[2]));
}

TEST(CollectiveReferenceTest, RequiresARendezvous) {
    TensorVector outputs{Tensor(element::f32, {2})};
    OV_EXPECT_THROW(make_all_reduce(element::f32, 0, 2)->evaluate(outputs, {Tensor(element::f32, {2})}, {}),
                    NodeValidationFailure,
                    HasSubstr("CollectiveRendezvous not found."));
}

TEST(CollectiveReferenceTest, AllReduceOfIntegersHasNoReference) {
    const TensorVector inputs{Tensor(element::i32, {2}), Tensor(element::i32, {2})};
    const auto all_reduce = make_all_reduce(element::i32, 0, 2);
    TensorVector outputs{Tensor(element::i32, {2})};
    EXPECT_FALSE(all_reduce->has_evaluate());
    EXPECT_FALSE(all_reduce->evaluate(outputs, {inputs[0]}, arrived(inputs)));
}

TEST(CollectiveReferenceTest, RejectsARankOfAnotherShape) {
    const TensorVector inputs{Tensor(element::f32, {2}), Tensor(element::f32, {3})};
    TensorVector outputs{Tensor(element::f32, {2})};
    OV_EXPECT_THROW(make_all_reduce(element::f32, 0, 2)->evaluate(outputs, {inputs[0]}, arrived(inputs)),
                    NodeValidationFailure,
                    HasSubstr("Rank 1 has an input of f32[3], rank 0 one of f32[2]."));
}

}  // namespace
}  // namespace ov::test
