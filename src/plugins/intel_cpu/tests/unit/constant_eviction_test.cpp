// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "constant_eviction.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "config.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "edge.h"
#include "graph.h"
#include "graph/dummy_node.hpp"
#include "graph_context.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "nodes/input.h"
#include "openvino/core/memory_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/loop.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/runtime/threading/istreams_executor.hpp"
#include "openvino/util/mmap_object.hpp"
#include "ov_ops/fully_connected.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "ov_ops/grouped_matmul_compressed.hpp"
#include "snippets/op/subgraph.hpp"
#include "transformations/cpu_opset/x64/op/llm_mlp.hpp"
#include "transformations/cpu_opset/x64/op/qkv_proj.hpp"
#include "utils/general_utils.h"
#include "weights_cache.hpp"

namespace ov::intel_cpu {
namespace {

using Evictions = std::vector<std::pair<size_t, size_t>>;

constexpr size_t mib = 1 << 20;
const size_t page = static_cast<size_t>(ov::util::get_system_page_size());

// A page-aligned stand-in for a mapped weights file that records the eviction hints it receives.
class FakeMapping final : public ov::MappedMemory {
public:
    explicit FakeMapping(size_t size) : m_storage(size + page), m_size(size) {
        const auto address = reinterpret_cast<uintptr_t>(m_storage.data());
        m_data = m_storage.data() + (page - address % page) % page;
    }

    const std::byte* data() const noexcept override {
        return m_data;
    }
    std::byte* data() noexcept override {
        return m_data;
    }
    size_t size() const noexcept override {
        return m_size;
    }
    std::optional<uint64_t> get_id() const noexcept override {
        return 1;
    }
    void hint_evict(size_t offset, size_t size) noexcept override {
        requests.emplace_back(offset, size);
        // Like the real mappings, ignore ranges smaller than a page.
        if (size >= page) {
            evictions.emplace_back(offset, size);
        }
    }
    ov::util::PrefetchToken hint_prefetch(size_t /*offset*/, size_t /*size*/) noexcept override {
        return {};
    }

    // Every hint received, including those the mapping ignores for being below a page.
    Evictions requests;
    Evictions evictions;

private:
    std::vector<std::byte> m_storage;
    std::byte* m_data;
    size_t m_size;
};

struct Weights {
    explicit Weights(size_t size)
        : mapping(std::make_shared<FakeMapping>(size)),
          root(std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::MappedMemory>>>(mapping->data(), size, mapping)) {}

    // A constant that views the mapping from `offset` on, the way the IR frontend creates them.
    // Without the descriptor only its address tells that it views the mapping.
    std::shared_ptr<ov::op::v0::Constant> constant(size_t offset,
                                                   const ov::Shape& shape,
                                                   const ov::element::Type& type = ov::element::u8,
                                                   bool withDescriptor = true) const {
        using View = ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>;
        const auto data = mapping->data() + offset;
        const auto size = ov::util::get_memory_size(type, ov::shape_size(shape));
        const auto view = withDescriptor ? std::make_shared<View>(data, size, root)
                                         : std::make_shared<View>(data, size, root, nullptr);
        return std::make_shared<ov::op::v0::Constant>(type, shape, view);
    }

    const Evictions& evictions() const {
        return mapping->evictions;
    }

    const Evictions& requests() const {
        return mapping->requests;
    }

    std::shared_ptr<FakeMapping> mapping;
    std::shared_ptr<ov::AlignedBuffer> root;
};

// A model that reads every listed constant once; a constant listed twice gets two consumers.
std::shared_ptr<ov::Model> modelReading(const std::vector<std::shared_ptr<ov::op::v0::Constant>>& constants,
                                        ov::ParameterVector parameters = {},
                                        ov::OutputVector outputs = {}) {
    for (const auto& constant : constants) {
        parameters.push_back(
            std::make_shared<ov::op::v0::Parameter>(constant->get_element_type(), constant->get_shape()));
        outputs.push_back(std::make_shared<ov::op::v1::Add>(parameters.back(), constant));
    }
    return std::make_shared<ov::Model>(outputs, parameters);
}

// The memory an Input node creates for a constant it does not copy.
MemoryPtr memoryOf(const std::shared_ptr<ov::op::v0::Constant>& constant) {
    static const dnnl::engine engine(dnnl::engine::kind::cpu, 0);
    return std::make_shared<Memory>(engine,
                                    CpuBlockedMemoryDesc(constant->get_element_type(), Shape(constant->get_shape())),
                                    constant->get_data_ptr());
}

GraphContext::CPtr contextOf(const Config& config = {}) {
    return std::make_shared<GraphContext>(config, nullptr, false);
}

std::shared_ptr<ConstantEvictionPlan> preparedPlan(const ov::Model& model) {
    auto plan = std::make_shared<ConstantEvictionPlan>();
    plan->init(model);
    return plan;
}

std::unique_ptr<Graph> createGraph(const std::shared_ptr<ov::Model>& model, const Config& config = {}) {
    auto graph = std::make_unique<Graph>();
    graph->SetConstantEvictionPlan(preparedPlan(*model));
    graph->Init(model, contextOf(config));
    graph->Activate();
    return graph;
}

Config configOf(Config::ModelType modelType) {
    Config config;
    config.modelType = modelType;
    return config;
}

// The address ranges a graph reports as still read.
ConstantEvictionPlan::AddressRanges rangesOf(const std::vector<std::shared_ptr<ov::op::v0::Constant>>& constants) {
    ConstantEvictionPlan::AddressRanges ranges;
    for (const auto& constant : constants) {
        const auto begin = reinterpret_cast<uintptr_t>(constant->get_data_ptr());
        ranges.emplace_back(begin, begin + constant->get_byte_size());
    }
    return ranges;
}

TEST(ConstantEvictionTest, EvictsGapsOutsideTheRangesStillReadOnce) {
    const Weights weights(8 * page);
    const auto first = weights.constant(2 * page, {page + 1});
    const auto second = weights.constant(6 * page - 1, {1});
    ConstantEvictionPlan plan;
    plan.init(*modelReading({first, second}));
    EXPECT_TRUE(weights.evictions().empty());

    plan.evictUnread(rangesOf({first, second}));
    plan.evictUnread({});

    EXPECT_EQ(weights.evictions(), (Evictions{{0, 2 * page}, {3 * page + 1, 3 * page - 2}, {6 * page, 2 * page}}));
}

TEST(ConstantEvictionTest, KeepsConstantsThatViewTheMappingWithoutADescriptor) {
    const Weights weights(4 * page);
    const auto undescribed = weights.constant(0, {2 * page}, ov::element::u8, false);
    const auto described = weights.constant(3 * page, {16});
    ConstantEvictionPlan plan;
    plan.init(*modelReading({undescribed, described}));

    plan.evictUnread(rangesOf({undescribed, described}));

    EXPECT_EQ(weights.evictions(), (Evictions{{2 * page, page}}));
}

TEST(ConstantEvictionTest, EvictsEveryMappingOfTheSameFile) {
    // FakeMapping reports the same source ID for both mappings, like two mappings of one file.
    const Weights first(4 * page);
    const Weights second(4 * page);
    const auto readFirst = first.constant(page, {16});
    const auto readSecond = second.constant(2 * page, {16});
    ConstantEvictionPlan plan;
    plan.init(*modelReading({readFirst, readSecond}));

    plan.evictUnread(rangesOf({readFirst, readSecond}));

    EXPECT_EQ(first.evictions(), (Evictions{{0, page}, {page + 16, 3 * page - 16}}));
    EXPECT_EQ(second.evictions(), (Evictions{{0, 2 * page}, {2 * page + 16, 2 * page - 16}}));
}

TEST(ConstantEvictionTest, EvictsMappingWithNoConstantsLeftAfterTransformation) {
    const Weights removed(4 * page);
    const Weights retained(4 * page);
    const auto originalWeight = removed.constant(page, {16});
    const auto liveWeight = retained.constant(page, {2 * page});
    const auto original = modelReading({originalWeight, liveWeight});
    const auto replacement = ov::op::v0::Constant::create(ov::element::u8, {16}, {1});
    const auto transformed = modelReading({replacement, liveWeight});

    ConstantEvictionPlan plan;
    plan.registerMappings(*original);
    plan.init(*transformed);
    EXPECT_TRUE(removed.evictions().empty());

    plan.evictUnread(rangesOf({liveWeight}));

    EXPECT_EQ(removed.evictions(), (Evictions{{0, 4 * page}}));
    EXPECT_EQ(retained.evictions(), (Evictions{{0, page}, {3 * page, page}}));
}

TEST(ConstantEvictionTest, KeepsConstantsOfSnippetsBodies) {
    const Weights weights(4 * page);
    const auto bodyParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{2 * page});
    const auto body = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::op::v1::Add>(bodyParameter, weights.constant(0, {2 * page}))},
        ov::ParameterVector{bodyParameter});
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{2 * page});
    const auto subgraph = std::make_shared<ov::snippets::op::Subgraph>(ov::OutputVector{parameter}, body);
    const auto read = weights.constant(3 * page, {16});
    ConstantEvictionPlan plan;
    plan.init(*modelReading({read}, {parameter}, {subgraph}));

    plan.evictUnread(rangesOf({read}));

    EXPECT_EQ(weights.evictions(), (Evictions{{2 * page, page}}));
}

TEST(ConstantEvictionTest, OnlyEvictsReleasedOuterWeightsNotOverlappingNestedGraphWeights) {
    const Weights weights(5 * page);
    const auto overlapsBody = weights.constant(0, {2 * page});
    const auto independent = weights.constant(3 * page, {page});
    const auto bodyWeight = weights.constant(2 * page - 1, {page});
    const auto tripCount = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {1});
    const auto condition = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{page});
    const auto bodyParam = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{page});
    const auto bodyValue = std::make_shared<ov::op::v1::Add>(bodyParam, bodyWeight);
    const auto loop = std::make_shared<ov::op::v5::Loop>(tripCount, condition);
    loop->set_function(
        std::make_shared<ov::Model>(ov::OutputVector{condition, bodyValue}, ov::ParameterVector{bodyParam}));
    loop->set_special_body_ports({-1, 0});
    loop->set_invariant_input(bodyParam, input);
    const auto model = modelReading({overlapsBody, independent}, {input}, {loop->get_iter_value(bodyValue, -1)});
    ConstantEvictionPlan plan;
    plan.registerMappings(*model);
    plan.init(*model);

    plan.onInputReleased(*overlapsBody, *memoryOf(overlapsBody));
    plan.onInputReleased(*bodyWeight, *memoryOf(bodyWeight));
    EXPECT_TRUE(weights.requests().empty());
    plan.onInputReleased(*independent, *memoryOf(independent));

    EXPECT_EQ(weights.requests(), (Evictions{{3 * page, page}}));
}

TEST(ConstantEvictionTest, EvictsACandidateOnceItIsReleased) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib});
    ConstantEvictionPlan plan;
    plan.init(*modelReading({constant}));
    const auto memory = memoryOf(constant);

    plan.onInputReleased(*constant, *memory);
    plan.onInputReleased(*constant, *memory);
    plan.evictUnread(rangesOf({constant}));

    EXPECT_FALSE(plan.hasPendingEvictions());
    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, SkipsSubPageSharedAndOverlappingConstants) {
    const Weights weights(page + 3 * mib);
    const auto small = weights.constant(0, {page - 1});
    const auto shared = weights.constant(page, {mib});
    const auto outer = weights.constant(page + mib, {2 * mib});
    const auto inner = weights.constant(page + 2 * mib, {mib});
    const auto model = modelReading({small, shared, shared, outer, inner});
    ConstantEvictionPlan plan;
    plan.init(*model);

    for (const auto& constant : {small, shared, outer, inner}) {
        plan.onInputReleased(*constant, *memoryOf(constant));
    }

    // The mapping drops sub-page hints, so check the requests: none may even be issued.
    EXPECT_TRUE(weights.requests().empty());
    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, EvictsACandidateOfExactlyOnePage) {
    const Weights weights(page);
    const auto constant = weights.constant(0, {page});
    ConstantEvictionPlan plan;
    plan.init(*modelReading({constant}));

    plan.onInputReleased(*constant, *memoryOf(constant));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, page}}));
}

TEST(ConstantEvictionTest, SkipsAConstantTheGraphCopied) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib});
    const auto model = modelReading({constant});
    ConstantEvictionPlan plan;
    plan.init(*model);
    const auto copy = std::make_shared<Memory>(dnnl::engine(dnnl::engine::kind::cpu, 0),
                                               CpuBlockedMemoryDesc(ov::element::u8, Shape{mib}));

    plan.onInputReleased(*constant, *copy);

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, SkipsAConstantASnippetsBodyConstantOverlaps) {
    const Weights weights(2 * mib);
    const auto outer = weights.constant(0, {mib});
    const ov::Shape bodyShape{mib + mib / 2};
    const auto bodyParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, bodyShape);
    const auto body = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::op::v1::Add>(bodyParameter, weights.constant(mib / 2, bodyShape))},
        ov::ParameterVector{bodyParameter});
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, bodyShape);
    const auto subgraph = std::make_shared<ov::snippets::op::Subgraph>(ov::OutputVector{parameter}, body);
    const auto model = modelReading({outer}, {parameter}, {subgraph});
    ConstantEvictionPlan plan;
    plan.init(*model);

    plan.onInputReleased(*outer, *memoryOf(outer));

    EXPECT_TRUE(weights.evictions().empty());
}

std::shared_ptr<ov::Model> modelConverting(const std::shared_ptr<ov::op::v0::Constant>& constant, size_t readers) {
    ov::ParameterVector parameters;
    ov::OutputVector outputs;
    for (size_t i = 0; i < readers; ++i) {
        const auto convert = std::make_shared<ov::op::v0::Convert>(constant, ov::element::i32);
        parameters.push_back(std::make_shared<ov::op::v0::Parameter>(ov::element::i32, constant->get_shape()));
        outputs.push_back(std::make_shared<ov::op::v1::Add>(parameters.back(), convert));
    }
    return std::make_shared<ov::Model>(outputs, parameters);
}

TEST(ConstantEvictionTest, GraphEvictsAConstantAfterItsConvertIsExecuted) {
    const Weights weights(mib);
    const auto model = modelConverting(weights.constant(0, {mib / sizeof(float)}, ov::element::f32), 1);

    createGraph(model);

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphEvictsAConstantOnceAllItsConstantReadersHaveRun) {
    const Weights weights(mib);
    const auto model = modelConverting(weights.constant(0, {mib / sizeof(float)}, ov::element::f32), 2);

    createGraph(model);

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

// The node shape checks cover only the oneDNN repack path.
TEST(ConstantEvictionTest, GraphEvictsUnreadConstantsOfDynamicModels) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib / sizeof(float)}, ov::element::f32);
    const auto converted = std::make_shared<ov::op::v0::Convert>(constant, ov::element::i32);
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::PartialShape{-1});
    const auto add = std::make_shared<ov::op::v1::Add>(parameter, converted);

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{add}, ov::ParameterVector{parameter}),
                configOf(Config::ModelType::CNN));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphKeepsAConstantARuntimeNodeStillReads) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib / sizeof(float)}, ov::element::f32);
    const auto converted = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, constant->get_shape());
    const auto add =
        std::make_shared<ov::op::v1::Add>(converted, std::make_shared<ov::op::v0::Convert>(constant, ov::element::i32));

    createGraph(modelReading({constant}, {converted}, {add}));

    EXPECT_TRUE(weights.evictions().empty());
}

// Read at run time unless the Input node copies it, which it does for f32 data with subnormals.
TEST(ConstantEvictionTest, GraphEvictsAConstantTheInputNodeCopied) {
    const Weights weights(mib);
    std::fill_n(reinterpret_cast<uint32_t*>(weights.mapping->data()), mib / sizeof(uint32_t), 1U);

    createGraph(modelReading({weights.constant(0, {mib / sizeof(float)}, ov::element::f32)}));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

// The Add keeps the node between it and the constant from being the model output.
std::shared_ptr<ov::Model> modelAddingTo(const ov::Output<ov::Node>& value) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(value.get_element_type(), value.get_shape());
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v1::Add>(parameter, value)},
                                       ov::ParameterVector{parameter});
}

TEST(ConstantEvictionTest, GraphEvictsAConstantAfterAnyConstantNodeHasReadIt) {
    const Weights weights(mib);
    const auto order = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1, 0});
    const auto transpose =
        std::make_shared<ov::op::v1::Transpose>(weights.constant(0, {256, 1024}, ov::element::f32), order);

    createGraph(modelAddingTo(transpose));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphEvictsEveryInputAConstantNodeHasRead) {
    const Weights weights(2 * mib);
    const auto add = std::make_shared<ov::op::v1::Add>(weights.constant(0, {mib / sizeof(float)}, ov::element::f32),
                                                       weights.constant(mib, {mib / sizeof(float)}, ov::element::f32));

    createGraph(modelAddingTo(add));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, 2 * mib}}));
}

// Neither constant spans a complete page, but the two together do.
TEST(ConstantEvictionTest, GraphEvictsThePageTwoReadConstantsShare) {
    const Weights weights(3 * page);
    const auto head = weights.constant(0, {page / 2});
    const auto tail = weights.constant(5 * page / 2, {page / 2});
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{page});
    const auto sum = std::make_shared<ov::op::v1::Add>(
        parameter,
        std::make_shared<ov::op::v1::Add>(weights.constant(page / 2, {page}), weights.constant(3 * page / 2, {page})));

    createGraph(modelReading({head, tail}, {parameter}, {sum}));

    EXPECT_EQ(weights.evictions(), (Evictions{{page / 2, 2 * page}}));
}

TEST(ConstantEvictionTest, GraphKeepsOnlyTheOverlapARuntimeNodeStillReads) {
    const Weights weights(2 * mib);
    const ov::Shape shape{mib / sizeof(float)};
    const auto converted = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape);
    const auto add = std::make_shared<ov::op::v1::Add>(
        converted,
        std::make_shared<ov::op::v0::Convert>(weights.constant(0, shape, ov::element::f32), ov::element::i32));

    createGraph(modelReading({weights.constant(mib / 2, shape, ov::element::f32)}, {converted}, {add}));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib / 2}, {3 * mib / 2, mib / 2}}));
}

TEST(ConstantEvictionTest, GraphKeepsAConstantReadThroughAView) {
    const Weights weights(mib);
    const auto shape = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{2}, {1024, 256});
    const auto reshape =
        std::make_shared<ov::op::v1::Reshape>(weights.constant(0, {256, 1024}, ov::element::f32), shape, false);

    createGraph(modelAddingTo(reshape));

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, GraphKeepsAConstantTheModelReturns) {
    const Weights weights(mib);

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{weights.constant(0, {mib})}, ov::ParameterVector{}));

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, GraphKeepsAConstantAnExecutedNodeReturnsInPlace) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {1, 4, 512, 512});
    const auto result = std::make_shared<ov::op::v0::Result>(constant);
    const auto context = contextOf();
    const auto input = std::make_shared<node::Input>(constant, context);
    const auto output = std::make_shared<node::Input>(result, context);
    const auto inPlace = std::make_shared<cpu_unit_test::DummyNode>(constant->get_shape(),
                                                                    ov::element::u8,
                                                                    "in_place",
                                                                    "DummyNode",
                                                                    context,
                                                                    LayoutType::ncsp,
                                                                    Edge::LOOK::LOOK_UP,
                                                                    true);
    const std::vector<EdgePtr> edges{std::make_shared<Edge>(input, inPlace, 0, 0),
                                     std::make_shared<Edge>(inPlace, output, 0, 0)};
    for (const auto& edge : edges) {
        Node::addEdge(edge);
    }

    Graph graph;
    graph.SetConstantEvictionPlan(preparedPlan(ov::Model(ov::ResultVector{result}, ov::ParameterVector{})));
    graph.CreateGraph({input, inPlace, output}, edges, context, "in_place_constant");

    ASSERT_TRUE(inPlace->isConstant());
    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, GraphKeepsGatheredEmbeddings) {
    const Weights weights(mib);
    const auto indices = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{4});
    const auto gather =
        std::make_shared<ov::op::v8::Gather>(weights.constant(0, {1024, 256}, ov::element::f32),
                                             indices,
                                             ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {0}));

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{gather}, ov::ParameterVector{indices}));

    EXPECT_TRUE(weights.evictions().empty());
}

std::shared_ptr<ov::Model> bodyAdding(const std::shared_ptr<ov::op::v0::Constant>& constant,
                                      const std::shared_ptr<ov::op::v0::Parameter>& parameter) {
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v1::Add>(parameter, constant)},
                                       ov::ParameterVector{parameter});
}

TEST(ConstantEvictionTest, GraphSweepsOuterWeightsAroundAnIf) {
    const Weights weights(3 * mib);
    const ov::Shape shape{mib / sizeof(float)};
    const auto parameterOf = [&shape](const ov::element::Type& type = ov::element::f32) {
        return std::make_shared<ov::op::v0::Parameter>(type, shape);
    };
    const auto condition = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{1});
    const auto value = parameterOf();
    const auto thenParameter = parameterOf();
    const auto elseParameter = parameterOf();
    const auto thenBody = bodyAdding(weights.constant(0, shape, ov::element::f32), thenParameter);
    const auto elseBody = bodyAdding(weights.constant(mib, shape, ov::element::f32), elseParameter);
    const auto branch = std::make_shared<ov::op::v8::If>(condition);
    branch->set_then_body(thenBody);
    branch->set_else_body(elseBody);
    branch->set_input(value, thenParameter, elseParameter);
    const auto output = branch->set_output(thenBody->get_results()[0], elseBody->get_results()[0]);
    const auto outerParameter = parameterOf(ov::element::i32);
    const auto outer = std::make_shared<ov::op::v1::Add>(
        outerParameter,
        std::make_shared<ov::op::v0::Convert>(weights.constant(2 * mib, shape, ov::element::f32), ov::element::i32));

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{output, outer},
                                            ov::ParameterVector{condition, value, outerParameter}));

    EXPECT_EQ(weights.evictions(), (Evictions{{2 * mib, mib}}));
}

TEST(ConstantEvictionTest, GraphSweepsOuterWeightsAroundALoop) {
    const Weights weights(2 * mib);
    const ov::Shape shape{mib / sizeof(float)};
    const auto tripCount = ov::op::v0::Constant::create(ov::element::i32, ov::Shape{}, {2});
    const auto condition = ov::op::v0::Constant::create(ov::element::boolean, ov::Shape{}, {true});
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto bodyParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto body = bodyAdding(weights.constant(0, shape, ov::element::f32), bodyParameter);
    const auto bodyValue = body->get_results()[0]->input_value(0);
    const auto loop = std::make_shared<ov::op::v5::Loop>(tripCount, condition);
    loop->set_function(
        std::make_shared<ov::Model>(ov::OutputVector{condition, bodyValue}, ov::ParameterVector{bodyParameter}));
    loop->set_special_body_ports({-1, 0});
    loop->set_invariant_input(bodyParameter, input);
    const auto outerParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, shape);
    const auto outer = std::make_shared<ov::op::v1::Add>(
        outerParameter,
        std::make_shared<ov::op::v0::Convert>(weights.constant(mib, shape, ov::element::f32), ov::element::i32));

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{loop->get_iter_value(bodyValue, -1), outer},
                                            ov::ParameterVector{input, outerParameter}));

    EXPECT_EQ(weights.evictions(), (Evictions{{mib, mib}}));
}

#if defined(OPENVINO_ARCH_X86_64)
#    if defined(OV_CPU_WITH_DNNL)
class ExpertWeightEvictionTest : public testing::TestWithParam<bool> {};

TEST_P(ExpertWeightEvictionTest, EvictsOnlyPackedMainWeightsAtCompileTime) {
    const bool grouped = GetParam();
    constexpr size_t groups = 4;
    constexpr size_t channels = 256;
    constexpr size_t features = 128;
    constexpr size_t groupBytes = channels * features;
    constexpr size_t weightBytes = groups * groupBytes;
    constexpr size_t scaleCount = groups * channels;
    constexpr size_t scaleBytes = scaleCount * sizeof(float);
    const Weights weights(weightBytes + scaleBytes + scaleCount);

    auto* mapped = weights.mapping->data();
    for (size_t group = 0; group < groups; ++group) {
        std::fill_n(mapped + group * groupBytes, groupBytes, static_cast<std::byte>(group + 2));
    }
    std::fill_n(reinterpret_cast<float*>(mapped + weightBytes), scaleCount, 1.f);
    std::fill_n(mapped + weightBytes + scaleBytes, scaleCount, std::byte{1});

    const auto data =
        std::make_shared<ov::op::v0::Parameter>(ov::element::f32,
                                                grouped ? ov::Shape{2, features} : ov::Shape{1, 2, features});
    const auto route =
        std::make_shared<ov::op::v0::Parameter>(ov::element::i32, grouped ? ov::Shape{groups} : ov::Shape{2, 1});
    const auto mainWeights = weights.constant(0, {groups, channels, features});
    const auto scales = weights.constant(weightBytes, {groups, channels, 1}, ov::element::f32);
    const auto zeroPoints = weights.constant(weightBytes + scaleBytes, {groups, channels, 1});
    std::shared_ptr<ov::Node> op;
    if (grouped) {
        op = std::make_shared<ov::op::internal::GroupedMatMulCompressed>(data, mainWeights, route, scales, zeroPoints);
    } else {
        const auto bias = std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0});
        op = std::make_shared<ov::op::internal::GatherMatmulCompressed>(data,
                                                                        mainWeights,
                                                                        route,
                                                                        bias,
                                                                        scales,
                                                                        zeroPoints);
    }
    const auto graph = createGraph(std::make_shared<ov::Model>(ov::OutputVector{op}, ov::ParameterVector{data, route}));
    const Evictions expected{{0, weightBytes}};
    ASSERT_EQ(weights.requests(), expected);

    const auto input = graph->getInputNodeByIndex(0)->getChildEdgeAt(0)->getMemoryPtr();
    std::fill_n(input->getDataAs<float>(), 2 * features, 1.f);
    const auto routing = graph->getInputNodeByIndex(1)->getChildEdgeAt(0)->getMemoryPtr();
    const auto infer = [&](int32_t firstGroup) {
        auto* routes = routing->getDataAs<int32_t>();
        if (grouped) {
            for (size_t group = 0; group < groups; ++group) {
                routes[group] = std::clamp(static_cast<int32_t>(group) - firstGroup + 1, 0, 2);
            }
        } else {
            routes[0] = firstGroup;
            routes[1] = firstGroup + 1;
        }
        graph->Infer();
        const auto output = graph->getOutputNodeByIndex(0)->getParentEdgeAt(0)->getMemoryPtr();
        const auto* values = output->getDataAs<float>();
        for (size_t row = 0; row < 2; ++row) {
            const auto expectedValue = static_cast<float>(features * (firstGroup + row + 1));
            for (size_t channel = 0; channel < channels; ++channel) {
                ASSERT_FLOAT_EQ(values[row * channels + channel], expectedValue);
            }
        }
        EXPECT_EQ(weights.requests(), expected);
    };
    infer(0);
    infer(1);
}

INSTANTIATE_TEST_SUITE_P(OneDnn,
                         ExpertWeightEvictionTest,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "GroupedMatMul" : "GatherMatmul";
                         });
#    endif

// The fused Relu rules out the MLAS executor, which packs the weights outside the private cache of the node.
std::shared_ptr<ov::Model> modelWithFullyConnected(const Weights& weights,
                                                   const ov::Output<ov::Node>& input,
                                                   const ov::ParameterVector& parameters,
                                                   size_t channels = 512) {
    const auto fullyConnected = std::make_shared<ov::op::internal::FullyConnected>(
        input,
        weights.constant(0, {channels, channels}, ov::element::f32),
        std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}));
    return std::make_shared<ov::Model>(ov::OutputVector{std::make_shared<ov::op::v0::Relu>(fullyConnected)},
                                       parameters);
}

std::shared_ptr<ov::Model> modelWithFullyConnected(const Weights& weights,
                                                   const ov::PartialShape& shape,
                                                   size_t channels = 512) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    return modelWithFullyConnected(weights, parameter, {parameter}, channels);
}

// The data is reshaped to a shape read at run time: the FullyConnected is dynamic, the model inputs are static.
std::shared_ptr<ov::Model> modelWithDynamicFullyConnected(const Weights& weights, size_t channels) {
    const auto data = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{32 * channels});
    const auto shape = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{3});
    const auto reshape = std::make_shared<ov::op::v1::Reshape>(data, shape, false);
    return modelWithFullyConnected(weights, reshape, {data, shape}, channels);
}

// Reshapes the data to [batch, 32 / batch, channels].
void inferWithBatch(Graph& graph, int32_t batch, int32_t channels) {
    auto* shape = graph.getInputNodeByIndex(1)->getChildEdgeAt(0)->getMemoryPtr()->getDataAs<int32_t>();
    shape[0] = batch;
    shape[1] = 32 / batch;
    shape[2] = channels;
    graph.Infer();
}

std::shared_ptr<ov::Model> modelWithConvolution(const Weights& weights, const ov::PartialShape& shape) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto channels = static_cast<size_t>(shape[1].get_length());
    const auto convolution =
        std::make_shared<ov::op::v1::Convolution>(parameter,
                                                  weights.constant(0, {channels, channels, 3, 3}, ov::element::f32),
                                                  ov::Strides{1, 1},
                                                  ov::CoordinateDiff{0, 0},
                                                  ov::CoordinateDiff{0, 0},
                                                  ov::Strides{1, 1});
    return std::make_shared<ov::Model>(ov::OutputVector{convolution}, ov::ParameterVector{parameter});
}

std::shared_ptr<ov::Model> modelWithDeconvolution(const Weights& weights, const ov::PartialShape& shape) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto channels = static_cast<size_t>(shape[1].get_length());
    const auto deconvolution = std::make_shared<ov::op::v1::ConvolutionBackpropData>(
        parameter,
        weights.constant(0, {channels, channels, 3, 3}, ov::element::f32),
        ov::Strides{1, 1},
        ov::CoordinateDiff{0, 0},
        ov::CoordinateDiff{0, 0},
        ov::Strides{1, 1});
    return std::make_shared<ov::Model>(ov::OutputVector{deconvolution}, ov::ParameterVector{parameter});
}

TEST(ConstantEvictionTest, GraphEvictsFusedLLMWeightsAtCompileTimeWithDynamicActivations) {
    if (!ov::with_cpu_x86_avx512_core_amx()) {
        GTEST_SKIP() << "Fused LLM executors require AMX";
    }
    // QKVProjection rejects fewer than three threads.
    if (parallel_get_max_threads() < 3) {
        GTEST_SKIP() << "Fused LLM executors require at least three threads";
    }

    constexpr int hidden = 1536;
    constexpr int projection = 256;
    constexpr size_t weightBytes = hidden * projection * 2;
    const Weights weights(6 * weightBytes);
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::bf16, ov::PartialShape{1, -1, hidden});
    const auto mlp = std::make_shared<LLMMLPNode>(
        ov::OutputVector{input,
                         weights.constant(0, {projection, hidden}, ov::element::f16),
                         weights.constant(weightBytes, {projection, hidden}, ov::element::f16),
                         weights.constant(2 * weightBytes, {hidden, projection}, ov::element::f16)},
        LLMMLPNode::Config{LLMMLPNode::ACT_FN::SILU,
                           false,
                           false,
                           hidden,
                           projection,
                           LLMMLPNode::GATE_UP_TYPE::SEPARATE});
    const auto qkv = std::make_shared<QKVProjectionNode>(
        ov::OutputVector{input,
                         weights.constant(3 * weightBytes, {projection, hidden}, ov::element::f16),
                         weights.constant(4 * weightBytes, {projection, hidden}, ov::element::f16),
                         weights.constant(5 * weightBytes, {projection, hidden}, ov::element::f16)},
        QKVProjectionNode::Config{false, hidden, projection, projection, projection, false});
    auto config = configOf(Config::ModelType::LLM);
    config.streamExecutorConfig = ov::threading::IStreamsExecutor::Config{"FusedEvictionTest", 1, 3};

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{mlp, qkv->output(0), qkv->output(1), qkv->output(2)},
                                            ov::ParameterVector{input}),
                config);

    auto evictions = weights.evictions();
    std::sort(evictions.begin(), evictions.end());
    EXPECT_EQ(evictions,
              (Evictions{{0, weightBytes},
                         {weightBytes, weightBytes},
                         {2 * weightBytes, weightBytes},
                         {3 * weightBytes, weightBytes},
                         {4 * weightBytes, weightBytes},
                         {5 * weightBytes, weightBytes}}));
}

TEST(ConstantEvictionTest, GraphEvictsFullyConnectedWeightsOfStaticModels) {
    const Weights weights(mib);

    createGraph(modelWithFullyConnected(weights, {32, 512}));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphEvictsLargeDynamicFullyConnectedWeightsOnlyForLLMs) {
    constexpr int32_t channels = 2048;
    constexpr size_t weightBytes = 16 * mib;
    const Weights cnnWeights(weightBytes);
    const Weights llmWeights(weightBytes);
    const auto cnn =
        createGraph(modelWithDynamicFullyConnected(cnnWeights, channels), configOf(Config::ModelType::CNN));
    const auto llm =
        createGraph(modelWithDynamicFullyConnected(llmWeights, channels), configOf(Config::ModelType::LLM));
    ASSERT_TRUE(llmWeights.evictions().empty());

    for (const auto batch : {1, 32}) {
        inferWithBatch(*cnn, batch, channels);
        inferWithBatch(*llm, batch, channels);
    }

    EXPECT_TRUE(cnnWeights.evictions().empty());
    EXPECT_EQ(llmWeights.evictions(), (Evictions{{0, weightBytes}}));
}

TEST(ConstantEvictionTest, GraphKeepsSmallDynamicFullyConnectedWeightsWhenConv1x1IsPossible) {
    if (!ov::with_cpu_x86_avx512_core()) {
        GTEST_SKIP() << "Conv1x1 requires AVX-512";
    }
    const Weights weights(mib);
    const auto graph = createGraph(modelWithDynamicFullyConnected(weights, 512), configOf(Config::ModelType::LLM));

    inferWithBatch(*graph, 32, 512);
    inferWithBatch(*graph, 1, 512);

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, GraphEvictsSmallDynamicFullyConnectedWeightsWhenWidthExcludesConv1x1) {
    const Weights weights(mib);
    const auto graph = createGraph(modelWithFullyConnected(weights, {-1, 1, 512}), configOf(Config::ModelType::LLM));
    const auto input = graph->getInputNodeByIndex(0)->getChildEdgeAt(0)->getMemoryPtr();
    input->redefineDesc(std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape{32, 1, 512}));
    std::fill_n(input->getDataAs<float>(), 32 * 512, 1.f);

    graph->Infer();

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphEvictsSmallDynamicFullyConnectedCompressedWeights) {
    if (!ov::with_cpu_x86_avx512_core_amx()) {
        GTEST_SKIP() << "This compressed FC test requires AMX";
    }
    constexpr size_t channels = 512;
    constexpr size_t weightBytes = channels * channels / 2;
    const Weights weights(weightBytes);
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1, channels});
    const auto fc = std::make_shared<ov::op::internal::FullyConnectedCompressed>(
        parameter,
        weights.constant(0, {channels, channels}, ov::element::u4),
        std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}),
        ov::op::v0::Constant::create(ov::element::f32, ov::Shape{channels, 1}, {1.f}));
    const auto graph = createGraph(std::make_shared<ov::Model>(ov::OutputVector{fc}, ov::ParameterVector{parameter}),
                                   configOf(Config::ModelType::LLM));
    const auto input = graph->getInputNodeByIndex(0)->getChildEdgeAt(0)->getMemoryPtr();
    input->redefineDesc(std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape{32, channels}));
    std::fill_n(input->getDataAs<float>(), 32 * channels, 1.f);

    graph->Infer();

    EXPECT_EQ(weights.evictions(), (Evictions{{0, weightBytes}}));
}

TEST(ConstantEvictionTest, GraphDefersDynamicFullyConnectedWeightEvictionAfterEmptyInput) {
    constexpr size_t channels = 2048;
    constexpr size_t weightBytes = 16 * mib;
    const Weights weights(weightBytes);
    const auto graph =
        createGraph(modelWithFullyConnected(weights, {-1, channels}, channels), configOf(Config::ModelType::LLM));
    const auto input = graph->getInputNodeByIndex(0)->getChildEdgeAt(0)->getMemoryPtr();

    input->redefineDesc(std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape{0, channels}));
    graph->Infer();
    graph->Infer();
    ASSERT_TRUE(weights.requests().empty());

    input->redefineDesc(std::make_shared<CpuBlockedMemoryDesc>(ov::element::f32, Shape{32, channels}));
    std::fill_n(input->getDataAs<float>(), 32 * channels, 1.f);
    graph->Infer();
    EXPECT_EQ(weights.requests(), (Evictions{{0, weightBytes}}));

    graph->Infer();
    EXPECT_EQ(weights.requests(), (Evictions{{0, weightBytes}}));
}

// A node whose shapes are static is repacked once, also in a model with dynamic shapes.
TEST(ConstantEvictionTest, GraphEvictsWeightsOfAStaticFullyConnectedInADynamicModel) {
    const Weights weights(mib);
    const auto model = modelWithFullyConnected(weights, {32, 512});
    const auto dynamic = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
    model->add_parameters({dynamic});
    model->add_results({std::make_shared<ov::op::v0::Result>(dynamic)});

    createGraph(model, configOf(Config::ModelType::CNN));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphNeverEvictsMatMulWeights) {
    const Weights weights(mib);
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{32, 512});
    const auto weightsConstant = weights.constant(0, {512, 512}, ov::element::f32);
    const auto matMul = std::make_shared<ov::op::v0::MatMul>(parameter, weightsConstant, false, true);

    createGraph(std::make_shared<ov::Model>(ov::OutputVector{matMul}, ov::ParameterVector{parameter}));

    EXPECT_TRUE(weights.evictions().empty());
}

// x64 convolutions use blocked weights, so the plain weights of the model are always repacked.
TEST(ConstantEvictionTest, GraphEvictsConvolutionWeightsAfterTheirRepack) {
    constexpr size_t channels = 256;
    constexpr size_t size = channels * channels * 3 * 3 * sizeof(float);
    const Weights weights(size);

    createGraph(modelWithConvolution(weights, {1, channels, 4, 4}));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, size}}));
}

TEST(ConstantEvictionTest, GraphEvictsDeconvolutionWeightsAfterTheirRepack) {
    constexpr size_t channels = 256;
    constexpr size_t size = channels * channels * 3 * 3 * sizeof(float);
    const Weights weights(size);

    createGraph(modelWithDeconvolution(weights, {1, channels, 4, 4}));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, size}}));
}

// Even for LLMs: a new input shape may select another convolution weights layout.
TEST(ConstantEvictionTest, GraphKeepsWeightsOfDynamicConvolutions) {
    constexpr size_t channels = 256;
    constexpr size_t size = channels * channels * 3 * 3 * sizeof(float);
    const Weights convolutionWeights(size);
    const Weights deconvolutionWeights(size);

    const auto convolution =
        createGraph(modelWithConvolution(convolutionWeights, {-1, channels, 4, 4}), configOf(Config::ModelType::LLM));
    const auto deconvolution = createGraph(modelWithDeconvolution(deconvolutionWeights, {-1, channels, 4, 4}),
                                           configOf(Config::ModelType::LLM));

    EXPECT_TRUE(convolutionWeights.evictions().empty());
    EXPECT_TRUE(deconvolutionWeights.evictions().empty());
    // Checked at their first inference too, where they still do not release the weights.
    for (const auto& graph : {convolution.get(), deconvolution.get()}) {
        for (const auto& node : graph->GetNodes()) {
            if (any_of(node->getType(), Type::Convolution, Type::Deconvolution)) {
                EXPECT_FALSE(node->isInputReleased(1)) << node->getName();
            }
        }
    }
}

// A node whose shapes are static is repacked once, also in a model with dynamic shapes.
TEST(ConstantEvictionTest, GraphEvictsWeightsOfAStaticConvolutionInADynamicModel) {
    constexpr size_t channels = 256;
    constexpr size_t size = channels * channels * 3 * 3 * sizeof(float);
    const Weights weights(size);
    const auto model = modelWithConvolution(weights, {1, channels, 4, 4});
    const auto dynamic = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
    model->add_parameters({dynamic});
    model->add_results({std::make_shared<ov::op::v0::Result>(dynamic)});

    createGraph(model, configOf(Config::ModelType::CNN));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, size}}));
}

#    ifndef SNIPPETS_LIBXSMM_TPP
// The Subgraph reads its packed weights from a memory of its own, from a repack or from the weights cache.
// With LIBXSMM, an f32 MatMul is lowered to BrgemmTPP, which reads the plain weights and never repacks them.
TEST(ConstantEvictionTest, GraphEvictsSnippetsMatMulWeightsOnceTheSubgraphPackedThem) {
    constexpr size_t dim = 512;
    constexpr size_t size = dim * dim * sizeof(float);
    const Weights weights(size);
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, 1, 32, dim});
    // The wrapped MatMul is a temporary, so the Subgraph is the only reader of the weights.
    const auto subgraph = ov::snippets::op::Subgraph::wrap_node_as_subgraph(
        std::make_shared<ov::op::v0::MatMul>(parameter, weights.constant(0, {dim, dim}, ov::element::f32)));
    const auto model = std::make_shared<ov::Model>(subgraph->outputs(), ov::ParameterVector{parameter});
    const auto weightsCache = std::make_shared<WeightsSharing>();
    const auto compile = [&]() {
        auto graph = std::make_unique<Graph>();
        graph->SetConstantEvictionPlan(preparedPlan(*model));
        graph->Init(model, std::make_shared<GraphContext>(Config{}, weightsCache, false));
        graph->Activate();
        return graph;
    };

    const auto repacking = compile();
    ASSERT_EQ(weights.evictions(), (Evictions{{0, size}}));

    // Keeps the first graph alive, so its packed weights stay in the cache.
    const auto reusing = compile();
    EXPECT_EQ(weights.evictions(), (Evictions{{0, size}, {0, size}}));
}
#    endif
#endif

}  // namespace
}  // namespace ov::intel_cpu
