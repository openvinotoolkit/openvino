// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "config.h"
#include "cpu_memory.h"
#include "graph.h"
#include "graph_context.h"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/concat.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/strided_slice.hpp"

using namespace ov::intel_cpu;

namespace {

std::shared_ptr<const ov::Model> buildDynamicIfPostOpsModel() {
    auto cond = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{1});
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});

    auto p_then = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto then_add =
        std::make_shared<ov::op::v1::Add>(p_then,
                                          ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {0.5f}));
    auto r_then = std::make_shared<ov::op::v0::Result>(then_add);
    auto then_body = std::make_shared<ov::Model>(ov::ResultVector{r_then}, ov::ParameterVector{p_then});

    auto p_else = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto else_mul =
        std::make_shared<ov::op::v1::Multiply>(p_else,
                                               ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {2.0f}));
    auto r_else = std::make_shared<ov::op::v0::Result>(else_mul);
    auto else_body = std::make_shared<ov::Model>(ov::ResultVector{r_else}, ov::ParameterVector{p_else});

    auto if_node = std::make_shared<ov::op::v8::If>(cond);
    if_node->set_friendly_name("if_node");
    if_node->set_then_body(then_body);
    if_node->set_else_body(else_body);
    if_node->set_input(x, p_then, p_else);
    auto if_out = if_node->set_output(r_then, r_else);

    auto ones = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{2, 4}, std::vector<float>(8, 1.0f));
    auto concat = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{ones, if_out, ones}, 0);
    auto add =
        std::make_shared<ov::op::v1::Add>(concat,
                                          ov::op::v0::Constant::create(ov::element::f32, ov::Shape{1, 1}, {1.0f}));
    add->set_friendly_name("post_concat_add");

    auto begin = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
    auto end = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {-1, 0});
    auto strides = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 1});
    auto slice = std::make_shared<ov::op::v1::StridedSlice>(add,
                                                            begin,
                                                            end,
                                                            strides,
                                                            std::vector<int64_t>{0, 1},
                                                            std::vector<int64_t>{0, 1});
    auto result = std::make_shared<ov::op::v0::Result>(slice);

    return std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{cond, x});
}

TEST(IfMemoryReuseTest, DynamicIfOutputDoesNotShareBlockWithNextSyncSection) {
    const auto model = buildDynamicIfPostOpsModel();

    Config config;
    config.inferencePrecision = ov::element::f32;
    const auto context = std::make_shared<GraphContext>(config, nullptr, false);

    Graph graph;
    graph.CreateGraph(model, context);

    NodePtr if_node;
    NodePtr add_node;
    for (const auto& node : graph.GetNodes()) {
        if (node->getType() == Type::If) {
            if_node = node;
        } else if (node->getName() == "post_concat_add") {
            add_node = node;
        }
    }
    ASSERT_NE(if_node, nullptr);
    ASSERT_NE(add_node, nullptr);

    const auto if_out_mem = if_node->getChildEdgeAt(0)->getMemoryPtr();
    const auto add_out_mem = add_node->getChildEdgeAt(0)->getMemoryPtr();
    EXPECT_NE(if_out_mem->getMemoryBlock(), add_out_mem->getMemoryBlock());

    const auto control_input = graph.getInputNodeByIndex(0);
    const auto x_input = graph.getInputNodeByIndex(1);
    const auto& output = graph.getOutputNodeByIndex(0)->getParentEdgeAt(0)->getMemory();

    constexpr std::array<size_t, 4> dims_sequence{1, 3, 2, 5};
    constexpr std::array<bool, 4> use_then_branch{true, true, false, false};

    for (size_t step = 0; step < dims_sequence.size(); ++step) {
        SCOPED_TRACE(step);
        const size_t rows = dims_sequence[step];
        const bool take_then = use_then_branch[step];

        x_input->redefineOutputMemory({{rows, 4}});

        auto* control_data = static_cast<uint8_t*>(control_input->getChildEdgeAt(0)->getMemory().getData());
        auto* x_data = static_cast<float*>(x_input->getChildEdgeAt(0)->getMemory().getData());

        control_data[0] = take_then ? 1 : 0;
        for (size_t i = 0; i < rows * 4; ++i) {
            x_data[i] = static_cast<float>(step * 100 + i + 1) * 0.25f;
        }

        std::vector<float> expected((rows + 2) * 4, 2.0f);
        for (size_t i = 0; i < rows * 4; ++i) {
            const float if_val = take_then ? (x_data[i] + 0.5f) : (x_data[i] * 2.0f);
            expected[4 + i] = if_val + 1.0f;
        }

        // First inference at this shape (may grow shared blocks if lifetimes are incorrect)
        graph.Infer();
        EXPECT_NE(if_out_mem->getData(), add_out_mem->getData());
        ASSERT_EQ(output.getStaticDims(), (VectorDims{rows + 2, 4}));
        const auto* out1_ptr = static_cast<const float*>(output.getData());
        std::vector<float> first_run(out1_ptr, out1_ptr + expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_NEAR(first_run[i], expected[i], 1e-5f) << "mismatch on first infer at index " << i;
        }

        // Second inference with identical inputs must match both the reference and first_run bit-for-bit
        graph.Infer();
        ASSERT_EQ(output.getStaticDims(), (VectorDims{rows + 2, 4}));
        const auto* out2_ptr = static_cast<const float*>(output.getData());
        std::vector<float> second_run(out2_ptr, out2_ptr + expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(first_run[i], second_run[i]) << "non-idempotent output at index " << i;
            EXPECT_NEAR(second_run[i], expected[i], 1e-5f) << "mismatch on second infer at index " << i;
        }
    }
}

}  // namespace
