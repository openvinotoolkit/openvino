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
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "config.h"
#include "cpu_memory.h"
#include "edge.h"
#include "graph.h"
#include "graph/dummy_node.hpp"
#include "graph_context.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/input.h"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/gather.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/transpose.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "ov_ops/fully_connected.hpp"
#include "snippets/op/subgraph.hpp"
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
        const auto size = ov::shape_size(shape) * type.size();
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

GraphContext::Ptr contextWithPlan(const std::shared_ptr<ov::Model>& model, const Config& config = {}) {
    auto context = std::make_shared<GraphContext>(config, nullptr, false);
    context->setConstantEvictionPlan(std::make_shared<ConstantEvictionPlan>(*model));
    return context;
}

void createGraph(const std::shared_ptr<ov::Model>& model, const Config& config = {}) {
    Graph graph;
    graph.Init(model, contextWithPlan(model, config));
    graph.Activate();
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
    // evictUnread requires coalesced ranges; constants of separate mappings come in heap-dependent address order.
    ConstantEvictionPlan::coalesce(ranges);
    return ranges;
}

TEST(ConstantEvictionTest, EvictsGapsOutsideTheRangesStillReadOnce) {
    const Weights weights(8 * page);
    const auto first = weights.constant(2 * page, {page + 1});
    const auto second = weights.constant(6 * page - 1, {1});
    ConstantEvictionPlan plan(*modelReading({first, second}));
    EXPECT_TRUE(weights.evictions().empty());

    plan.evictUnread(rangesOf({first, second}));
    plan.evictUnread({});

    EXPECT_EQ(weights.evictions(), (Evictions{{0, 2 * page}, {3 * page + 1, 3 * page - 2}, {6 * page, 2 * page}}));
}

TEST(ConstantEvictionTest, KeepsConstantsThatViewTheMappingWithoutADescriptor) {
    const Weights weights(4 * page);
    const auto undescribed = weights.constant(0, {2 * page}, ov::element::u8, false);
    const auto described = weights.constant(3 * page, {16});
    ConstantEvictionPlan plan(*modelReading({undescribed, described}));

    plan.evictUnread(rangesOf({undescribed, described}));

    EXPECT_EQ(weights.evictions(), (Evictions{{2 * page, page}}));
}

TEST(ConstantEvictionTest, EvictsEveryMappingOfTheSameFile) {
    // FakeMapping reports the same source ID for both mappings, like two mappings of one file.
    const Weights first(4 * page);
    const Weights second(4 * page);
    const auto readFirst = first.constant(page, {16});
    const auto readSecond = second.constant(2 * page, {16});
    ConstantEvictionPlan plan(*modelReading({readFirst, readSecond}));

    plan.evictUnread(rangesOf({readFirst, readSecond}));

    EXPECT_EQ(first.evictions(), (Evictions{{0, page}, {page + 16, 3 * page - 16}}));
    EXPECT_EQ(second.evictions(), (Evictions{{0, 2 * page}, {2 * page + 16, 2 * page - 16}}));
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
    ConstantEvictionPlan plan(*modelReading({read}, {parameter}, {subgraph}));

    plan.evictUnread(rangesOf({read}));

    EXPECT_EQ(weights.evictions(), (Evictions{{2 * page, page}}));
}

TEST(ConstantEvictionTest, DoesNothingForModelsWithNestedGraphs) {
    const Weights weights(mib + page);
    const auto constant = weights.constant(0, {mib});
    const auto condition = std::make_shared<ov::op::v0::Parameter>(ov::element::boolean, ov::Shape{1});
    const auto input = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1});
    const auto thenParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1});
    const auto elseParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{1});
    const auto thenResult = std::make_shared<ov::op::v0::Result>(thenParameter);
    const auto elseResult = std::make_shared<ov::op::v0::Result>(elseParameter);
    const auto nested = std::make_shared<ov::op::v8::If>(condition);
    nested->set_then_body(
        std::make_shared<ov::Model>(ov::ResultVector{thenResult}, ov::ParameterVector{thenParameter}));
    nested->set_else_body(
        std::make_shared<ov::Model>(ov::ResultVector{elseResult}, ov::ParameterVector{elseParameter}));
    nested->set_input(input, thenParameter, elseParameter);
    const auto model = modelReading({constant}, {condition, input}, {nested->set_output(thenResult, elseResult)});

    ConstantEvictionPlan plan(*model);
    const auto memory = memoryOf(constant);
    plan.bind(*constant, memory);
    plan.finishBinding();
    plan.onSourceReadComplete(memory);
    plan.evictUnread({});

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, EvictsACandidateOnceAfterItsOwnReadCompletes) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib});
    const auto model = modelReading({constant});
    ConstantEvictionPlan plan(*model);
    const auto memory = memoryOf(constant);
    plan.bind(*constant, memory);
    plan.finishBinding();

    plan.onSourceReadComplete(memoryOf(constant));
    EXPECT_TRUE(weights.evictions().empty());

    plan.onSourceReadComplete(memory);
    plan.onSourceReadComplete(memory);
    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, SkipsSubPageSharedAndOverlappingConstants) {
    const Weights weights(page + 3 * mib);
    const auto small = weights.constant(0, {page - 1});
    const auto shared = weights.constant(page, {mib});
    const auto outer = weights.constant(page + mib, {2 * mib});
    const auto inner = weights.constant(page + 2 * mib, {mib});
    const auto model = modelReading({small, shared, shared, outer, inner});
    ConstantEvictionPlan plan(*model);

    std::vector<MemoryPtr> memories;
    for (const auto& constant : {small, shared, outer, inner}) {
        memories.push_back(memoryOf(constant));
        plan.bind(*constant, memories.back());
    }
    plan.finishBinding();
    for (const auto& memory : memories) {
        plan.onSourceReadComplete(memory);
    }

    // The mapping drops sub-page hints, so check the requests: none may even be issued.
    EXPECT_TRUE(weights.requests().empty());
    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, EvictsACandidateOfExactlyOnePage) {
    const Weights weights(page);
    const auto constant = weights.constant(0, {page});
    ConstantEvictionPlan plan(*modelReading({constant}));
    const auto memory = memoryOf(constant);

    plan.bind(*constant, memory);
    plan.finishBinding();
    plan.onSourceReadComplete(memory);

    EXPECT_EQ(weights.evictions(), (Evictions{{0, page}}));
}

TEST(ConstantEvictionTest, SkipsAConstantTheGraphCopied) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib});
    const auto model = modelReading({constant});
    ConstantEvictionPlan plan(*model);
    const auto copy = std::make_shared<Memory>(dnnl::engine(dnnl::engine::kind::cpu, 0),
                                               CpuBlockedMemoryDesc(ov::element::u8, Shape{mib}));

    plan.bind(*constant, copy);
    plan.finishBinding();
    plan.onSourceReadComplete(copy);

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
    ConstantEvictionPlan plan(*model);

    const auto memory = memoryOf(outer);
    plan.bind(*outer, memory);
    plan.finishBinding();
    plan.onSourceReadComplete(memory);

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, WeightsRepackIsReportedOnlyWhenItReallyHappens) {
    constexpr size_t dim = 512;
    const Weights weights(dim * dim * sizeof(float));
    const auto constant = weights.constant(0, {dim, dim}, ov::element::f32);
    const auto graphContext = contextWithPlan(modelReading({constant}));
    const auto context =
        std::make_shared<ExecutorContext>(graphContext,
                                          std::vector<impl_desc_type>{},
                                          std::make_shared<std::unordered_map<std::string, MemoryPtr>>());
    using Format = dnnl::memory::format_tag;
    const auto f32 = dnnl::memory::data_type::f32;
    const auto source = std::make_shared<DnnlBlockedMemoryDesc>(Shape{dim, dim}, f32, Format::ab);
    const auto transposed = std::make_shared<DnnlBlockedMemoryDesc>(Shape{dim, dim}, f32, Format::ba);
    const auto blocked = std::make_shared<DnnlBlockedMemoryDesc>(Shape{dim, dim}, f32, Format::AB16b64a);
    const auto memory = std::make_shared<Memory>(graphContext->getEngine(), source, constant->get_data_ptr());

    // Packed before the constant is bound, so the next request for this layout is a cache hit.
    utils::prepareWeightsMemory(source, transposed, memory, context);
    const auto& plan = graphContext->getConstantEvictionPlan();
    plan->bind(*constant, memory);
    plan->finishBinding();
    utils::prepareWeightsMemory(source, transposed, memory, context);
    EXPECT_TRUE(weights.evictions().empty());

    utils::prepareWeightsMemory(source, blocked, memory, context);
    EXPECT_EQ(weights.evictions(), (Evictions{{0, dim * dim * sizeof(float)}}));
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
    const auto converted = std::make_shared<ov::op::v0::Parameter>(ov::element::i32, ov::Shape{mib});
    const auto add = std::make_shared<ov::op::v1::Add>(
        converted,
        std::make_shared<ov::op::v0::Convert>(weights.constant(0, {mib}), ov::element::i32));

    createGraph(modelReading({weights.constant(mib / 2, {mib})}, {converted}, {add}));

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

TEST(ConstantEvictionTest, GraphKeepsAConstantAnExecutedNodeReturnsInPlace) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {1, 4, 512, 512});
    const auto result = std::make_shared<ov::op::v0::Result>(constant);
    const auto context = contextWithPlan(std::make_shared<ov::Model>(ov::ResultVector{result}, ov::ParameterVector{}));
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

#if defined(OPENVINO_ARCH_X86_64)
// Compiles the graph and then reports a repack of the weights of every `type` node, as a later inference would.
void createGraphAndRepack(const std::shared_ptr<ov::Model>& model, Type type, const Config& config = {}) {
    const auto context = contextWithPlan(model, config);
    Graph graph;
    graph.Init(model, context);
    graph.Activate();
    for (const auto& node : graph.GetNodes()) {
        if (node->getType() == type) {
            context->getConstantEvictionPlan()->onSourceReadComplete(node->getSrcMemoryAtPort(1));
        }
    }
}

std::shared_ptr<ov::Model> modelWithFullyConnected(const Weights& weights, const ov::PartialShape& shape) {
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, shape);
    const auto fullyConnected = std::make_shared<ov::op::internal::FullyConnected>(
        parameter,
        weights.constant(0, {512, 512}, ov::element::f32),
        std::make_shared<ov::op::v0::Constant>(ov::element::dynamic, ov::Shape{0}));
    return std::make_shared<ov::Model>(ov::OutputVector{fullyConnected}, ov::ParameterVector{parameter});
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

TEST(ConstantEvictionTest, GraphEvictsFullyConnectedWeightsOfStaticModels) {
    const Weights weights(mib);

    createGraphAndRepack(modelWithFullyConnected(weights, {32, 512}), Type::FullyConnected);

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

// A dynamic FullyConnected keeps a single weights layout only in LLMs.
TEST(ConstantEvictionTest, GraphEvictsWeightsOfADynamicFullyConnectedOnlyForLLMs) {
    const Weights cnnWeights(mib);
    const Weights llmWeights(mib);

    createGraphAndRepack(modelWithFullyConnected(cnnWeights, {-1, 512}),
                         Type::FullyConnected,
                         configOf(Config::ModelType::CNN));
    createGraphAndRepack(modelWithFullyConnected(llmWeights, {-1, 512}),
                         Type::FullyConnected,
                         configOf(Config::ModelType::LLM));

    EXPECT_TRUE(cnnWeights.evictions().empty());
    EXPECT_EQ(llmWeights.evictions(), (Evictions{{0, mib}}));
}

// A node whose shapes are static is repacked once, also in a model with dynamic shapes.
TEST(ConstantEvictionTest, GraphEvictsWeightsOfAStaticFullyConnectedInADynamicModel) {
    const Weights weights(mib);
    const auto model = modelWithFullyConnected(weights, {32, 512});
    const auto dynamic = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::PartialShape{-1});
    model->add_parameters({dynamic});
    model->add_results({std::make_shared<ov::op::v0::Result>(dynamic)});

    createGraphAndRepack(model, Type::FullyConnected, configOf(Config::ModelType::CNN));

    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, GraphNeverEvictsMatMulWeights) {
    const Weights weights(mib);
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{32, 512});
    const auto weightsConstant = weights.constant(0, {512, 512}, ov::element::f32);
    const auto matMul = std::make_shared<ov::op::v0::MatMul>(parameter, weightsConstant, false, true);

    createGraphAndRepack(std::make_shared<ov::Model>(ov::OutputVector{matMul}, ov::ParameterVector{parameter}),
                         Type::MatMul);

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

    createGraphAndRepack(modelWithConvolution(convolutionWeights, {-1, channels, 4, 4}),
                         Type::Convolution,
                         configOf(Config::ModelType::LLM));
    createGraphAndRepack(modelWithDeconvolution(deconvolutionWeights, {-1, channels, 4, 4}),
                         Type::Deconvolution,
                         configOf(Config::ModelType::LLM));

    EXPECT_TRUE(convolutionWeights.evictions().empty());
    EXPECT_TRUE(deconvolutionWeights.evictions().empty());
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
// The Subgraph repacks into a memory of its own; the eviction must still find the memory the Input node bound.
// With LIBXSMM, an f32 MatMul is lowered to BrgemmTPP, which reads the plain weights and never repacks them.
TEST(ConstantEvictionTest, GraphEvictsSnippetsMatMulWeightsOnlyAfterARealRepack) {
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
        const auto context = std::make_shared<GraphContext>(Config{}, weightsCache, false);
        context->setConstantEvictionPlan(std::make_shared<ConstantEvictionPlan>(*model));
        graph->Init(model, context);
        graph->Activate();
        return graph;
    };

    const auto repacking = compile();
    ASSERT_EQ(weights.evictions(), (Evictions{{0, size}}));

    // Keeps the first graph alive, so its packed weights stay in the cache.
    const auto reusing = compile();
    EXPECT_EQ(weights.evictions(), (Evictions{{0, size}}));
}
#    endif
#endif

}  // namespace
}  // namespace ov::intel_cpu
