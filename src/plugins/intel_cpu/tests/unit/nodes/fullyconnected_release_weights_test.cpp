// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#if defined(OV_CPU_WITH_ACL)

#    include <gmock/gmock.h>
#    include <gtest/gtest.h>

#    include <cstring>
#    include <vector>

#    include "compiled_model.h"
#    include "graph.h"
#    include "nodes/fullyconnected.h"
#    include "openvino/op/constant.hpp"
#    include "openvino/op/convert.hpp"
#    include "openvino/op/multiply.hpp"
#    include "openvino/op/parameter.hpp"
#    include "openvino/op/reshape.hpp"
#    include "openvino/op/result.hpp"
#    include "openvino/runtime/system_conf.hpp"
#    include "ov_ops/fully_connected.hpp"
#    include "unit_test_utils/mocks/openvino/runtime/mock_icore.hpp"
#    include "unit_test_utils/mocks/openvino/runtime/mock_iplugin.hpp"

using namespace ov::intel_cpu;
using namespace ov::op;

namespace {

constexpr size_t IC = 64, OC = 48, groups = 2;

std::shared_ptr<ov::Model> makeModel(const ov::element::Type& type) {
    std::vector<int> values(OC * IC);
    for (size_t i = 0; i < values.size(); i++) {
        values[i] = static_cast<int>(i * 7 % 16) - 8;
    }
    std::vector<float> scales(OC * groups);
    for (size_t i = 0; i < scales.size(); i++) {
        scales[i] = 0.1F + 0.01F * static_cast<float>(i);
    }
    const auto constant = v0::Constant::create(ov::element::i4, {OC, groups, IC / groups}, values);
    const auto multiply = std::make_shared<v1::Multiply>(std::make_shared<v0::Convert>(constant, type),
                                                         v0::Constant::create(type, {OC, groups, 1}, scales));
    const auto reshape =
        std::make_shared<v1::Reshape>(multiply, v0::Constant::create(ov::element::i32, {2}, {OC, IC}), false);
    const auto data = std::make_shared<v0::Parameter>(type, ov::PartialShape{-1, IC});
    const auto fc = std::make_shared<internal::FullyConnected>(data, reshape);
    return std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{data});
}

std::shared_ptr<node::FullyConnected> findFullyConnected(const Graph& graph) {
    for (const auto& graphNode : graph.GetNodes()) {
        if (graphNode->getType() == Type::FullyConnected) {
            return std::static_pointer_cast<node::FullyConnected>(graphNode);
        }
    }
    return nullptr;
}

class ThrowingMemory : public Memory {
public:
    using Memory::Memory;
    void* getData() const override {
        OPENVINO_THROW("Expected failure");
    }
};

// Counts the buffers between the i4 constant and the FullyConnected node, and how many of them still hold data
std::pair<size_t, size_t> countBuffers(const ov::element::Type& type) {
    const auto core = std::make_shared<testing::NiceMock<ov::MockICore>>();
    const auto plugin = std::make_shared<testing::NiceMock<ov::MockIPlugin>>();
    plugin->set_core(core);
    const auto compiled = std::make_shared<const CompiledModel>(makeModel(type), plugin, Config(), false);

    const CompiledModelHolder holder(compiled);
    const auto node = findFullyConnected(holder.graph());
    OPENVINO_ASSERT(node);
    size_t buffers = 0, held = 0;
    for (auto edge = node->getParentEdgeAt(1); edge->getParent()->getType() != Type::Input;
         edge = edge->getParent()->getParentEdgeAt(0)) {
        held += edge->getMemoryPtr()->getMemoryBlock()->getRawPtr() != nullptr;
        buffers++;
    }
    return {buffers, held};
}

}  // namespace

TEST(FullyConnectedReleaseWeightsTest, CompiledModelReleasesDecompressedWeights) {
    if (!ov::with_cpu_neon_fp16()) {
        GTEST_SKIP();
    }
    const auto [buffers, held] = countBuffers(ov::element::f16);
    EXPECT_GT(buffers, 0U);
    EXPECT_EQ(held, 0U);
}

// In f32 KleidiAI takes over from ACL and looks packed weights up in the cache by data address. A freed address can be
// given to another layer's weights, which would then get this layer's pack, so f32 weights must stay allocated.
TEST(FullyConnectedReleaseWeightsTest, CompiledModelKeepsF32Weights) {
    const auto [buffers, held] = countBuffers(ov::element::f32);
    EXPECT_GT(buffers, 0U);
    EXPECT_EQ(held, buffers);
}

// If ACL rejects a shape at runtime (more than 2^31 - 17 elements), the next executor (oneDNN in f16) reads the
// original weights after they have been freed. They must be decompressed again to exactly the same values.
TEST(FullyConnectedReleaseWeightsTest, WeightsAreDecompressedAgainOnDemand) {
    if (!ov::with_cpu_neon_fp16()) {
        GTEST_SKIP();
    }
    const std::shared_ptr<const ov::Model> model = makeModel(ov::element::f16);
    Graph graph;
    graph.CreateGraph(model, std::make_shared<GraphContext>(Config(), std::make_shared<WeightsSharing>(), false));

    const auto node = findFullyConnected(graph);
    ASSERT_NE(node, nullptr);
    const auto weights = [&] {
        return node->getParentEdgeAt(1)->getMemoryPtr();
    };
    const auto* data_before = weights()->getDataAs<const ov::float16>();
    const std::vector<ov::float16> expected(data_before, data_before + OC * IC);
    // Convert -> Multiply -> Reshape
    const auto reshape = node->getParentEdgeAt(1)->getParent();
    const auto multiply = reshape->getParentEdgeAt(0)->getParent();
    const std::weak_ptr<IMemory> converted = multiply->getParentEdgeAt(0)->getMemoryPtr();
    const std::weak_ptr<IMemory> scaled = reshape->getParentEdgeAt(0)->getMemoryPtr();

    node->releaseDecompressedWeights();

    EXPECT_TRUE(converted.expired());
    EXPECT_TRUE(scaled.expired());
    EXPECT_EQ(weights()->getStaticDims(), (VectorDims{OC, IC}));

    // Fail in Multiply, after Convert has been executed
    const std::vector<EdgePtr> edges{node->getParentEdgeAt(1),
                                     reshape->getParentEdgeAt(0),
                                     multiply->getParentEdgeAt(0)};
    std::vector<MemoryPtr> released;
    for (const auto& edge : edges) {
        released.push_back(edge->getMemoryPtr());
    }
    const auto scalesEdge = multiply->getParentEdgeAt(1);
    const auto scales = scalesEdge->getMemoryPtr();
    scalesEdge->replaceMemory(std::make_shared<ThrowingMemory>(node->getEngine(), scales->getDescPtr()));
    EXPECT_THROW(std::ignore = weights()->getData(), ov::Exception);
    for (size_t i = 0; i < edges.size(); i++) {
        EXPECT_EQ(edges[i]->getMemoryPtr(), released[i]) << i;
    }

    scalesEdge->replaceMemory(scales);
    const auto* restored = weights()->getData();
    EXPECT_EQ(std::memcmp(restored, expected.data(), expected.size() * sizeof(ov::float16)), 0);
    // The second read returns the same buffer
    EXPECT_EQ(weights()->getData(), restored);
}

#endif  // OV_CPU_WITH_ACL
