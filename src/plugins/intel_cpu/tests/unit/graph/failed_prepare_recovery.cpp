// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <vector>

#include "config.h"
#include "edge.h"
#include "graph.h"
#include "graph_context.h"
#include "nodes/input.h"
#include "nodes/softmax.h"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/softmax.hpp"

namespace ov::intel_cpu {
namespace {

constexpr char prepare_failure[] = "Injected failure after preparing Softmax parameters";

class FailingPrepareSoftmax : public node::SoftMax {
public:
    using node::SoftMax::SoftMax;

    void prepareParams() override {
        node::SoftMax::prepareParams();
        prepared_rows = getSrcMemoryAtPort(0)->getStaticDims().front();
        OPENVINO_ASSERT(prepared_rows != 2, prepare_failure);
    }

    size_t prepared_rows = 0;
};

class PrepareRecoveryGraph : public Graph {
public:
    bool uses_parallel_preparation() const {
        return status == Status::ReadyDynamic;
    }
};

TEST(FailedPrepareRecovery, ValidInferenceAfterParallelPrepareParamsFailure) {
    if (parallel_get_max_threads() < 2) {
        GTEST_SKIP() << "Parallel dynamic preparation requires at least two threads";
    }

    auto context = std::make_shared<GraphContext>(Config{}, nullptr, false);
    auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, 4});
    auto input = std::make_shared<node::Input>(parameter, context);
    auto op = std::make_shared<ov::op::v1::Softmax>(parameter, 1);
    auto failing_node = std::make_shared<FailingPrepareSoftmax>(op, context);
    std::vector<NodePtr> nodes{input, failing_node};
    std::vector<EdgePtr> edges;
    const auto append = [&](const NodePtr& next) {
        auto edge = std::make_shared<Edge>(nodes.back(), next, 0, 0);
        Node::addEdge(edge);
        edges.push_back(edge);
        nodes.push_back(next);
    };
    auto input_edge = std::make_shared<Edge>(input, failing_node, 0, 0);
    Node::addEdge(input_edge);
    edges.push_back(input_edge);
    for (size_t index = 0; index < 12; ++index) {
        op = std::make_shared<ov::op::v1::Softmax>(op, 1);
        append(std::make_shared<node::SoftMax>(op, context));
    }
    append(std::make_shared<node::Input>(std::make_shared<ov::op::v0::Result>(op), context));

    PrepareRecoveryGraph graph;
    graph.CreateGraph(nodes, edges, context, "FailedPrepareRecovery");
    ASSERT_TRUE(graph.uses_parallel_preparation());

    const auto set_input = [&](size_t rows) {
        input->redefineOutputMemory({{rows, 4}});
        auto* data = static_cast<float*>(input_edge->getMemory().getData());
        for (size_t index = 0; index < rows * 4; ++index) {
            data[index] = static_cast<float>(index + 1);
        }
    };
    const auto& output = graph.getOutputNodeByIndex(0)->getParentEdgeAt(0)->getMemory();
    set_input(1);
    ASSERT_NO_THROW(graph.Infer());
    ASSERT_EQ(output.getStaticDims(), (VectorDims{1, 4}));
    const auto* expected_data = static_cast<const float*>(output.getData());
    const std::vector<float> expected(expected_data, expected_data + 4);

    set_input(2);
    EXPECT_THAT(
        [&] {
            graph.Infer();
        },
        testing::ThrowsMessage<ov::Exception>(testing::HasSubstr(prepare_failure)));
    ASSERT_EQ(failing_node->prepared_rows, 2);

    set_input(1);
    ASSERT_NO_THROW(graph.Infer());
    EXPECT_EQ(failing_node->prepared_rows, 1);
    ASSERT_EQ(output.getStaticDims(), (VectorDims{1, 4}));
    EXPECT_TRUE(std::equal(expected.begin(), expected.end(), static_cast<const float*>(output.getData())));
}

}  // namespace
}  // namespace ov::intel_cpu