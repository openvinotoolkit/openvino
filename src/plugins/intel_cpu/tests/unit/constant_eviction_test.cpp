// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "constant_eviction.hpp"

#include <gtest/gtest.h>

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
#include "graph.h"
#include "graph_context.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "openvino/core/model.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/convolution.hpp"
#include "openvino/op/if.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "openvino/util/mmap_object.hpp"
#include "snippets/op/subgraph.hpp"

namespace ov::intel_cpu {
namespace {

using Evictions = std::vector<std::pair<size_t, size_t>>;
using ReadKind = ConstantEvictionPlan::ReadKind;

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
        evictions.emplace_back(offset, size);
    }
    void hint_prefetch(size_t /*offset*/, size_t /*size*/) noexcept override {}
    ov::util::PrefetchToken hint_prefetch_async(size_t /*offset*/, size_t /*size*/) noexcept override {
        return {};
    }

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
    std::shared_ptr<ov::op::v0::Constant> constant(size_t offset,
                                                   const ov::Shape& shape,
                                                   const ov::element::Type& type = ov::element::u8) const {
        const auto view =
            std::make_shared<ov::SharedBuffer<std::shared_ptr<ov::AlignedBuffer>>>(mapping->data() + offset,
                                                                                   ov::shape_size(shape) * type.size(),
                                                                                   root);
        return std::make_shared<ov::op::v0::Constant>(type, shape, view);
    }

    const Evictions& evictions() const {
        return mapping->evictions;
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

GraphContext::Ptr contextWithPlan(const std::shared_ptr<ov::Model>& model) {
    auto context = std::make_shared<GraphContext>(Config{}, nullptr, false);
    context->setConstantEvictionPlan(std::make_shared<ConstantEvictionPlan>(*model));
    return context;
}

void createGraph(const std::shared_ptr<ov::Model>& model) {
    Graph graph;
    graph.Init(model, contextWithPlan(model));
    graph.Activate();
}

TEST(ConstantEvictionTest, EvictsCompletePagesNoConstantRefersTo) {
    const Weights weights(8 * page);
    const auto model = modelReading({weights.constant(2 * page, {page + 1}), weights.constant(6 * page - 1, {1})});

    const ConstantEvictionPlan plan(*model);

    EXPECT_EQ(weights.evictions(), (Evictions{{0, 2 * page}, {4 * page, page}, {6 * page, 2 * page}}));
}

TEST(ConstantEvictionTest, KeepsConstantsOfSnippetsBodies) {
    const Weights weights(4 * page);
    const auto bodyParameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{2 * page});
    const auto body = std::make_shared<ov::Model>(
        ov::OutputVector{std::make_shared<ov::op::v1::Add>(bodyParameter, weights.constant(0, {2 * page}))},
        ov::ParameterVector{bodyParameter});
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::u8, ov::Shape{2 * page});
    const auto subgraph = std::make_shared<ov::snippets::op::Subgraph>(ov::OutputVector{parameter}, body);
    const auto model = modelReading({weights.constant(3 * page, {16})}, {parameter}, {subgraph});

    const ConstantEvictionPlan plan(*model);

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
    plan.bind(*constant, memory, ReadKind::WeightRepack);
    plan.finishBinding();
    plan.onSourceReadComplete(memory, ReadKind::WeightRepack);

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, EvictsACandidateOnceAfterItsOwnReadCompletes) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib});
    const auto model = modelReading({constant});
    ConstantEvictionPlan plan(*model);
    const auto memory = memoryOf(constant);
    plan.bind(*constant, memory, ReadKind::WeightRepack);
    plan.finishBinding();

    plan.onSourceReadComplete(memory, ReadKind::ConstantTransform);
    plan.onSourceReadComplete(memoryOf(constant), ReadKind::WeightRepack);
    EXPECT_TRUE(weights.evictions().empty());

    plan.onSourceReadComplete(memory, ReadKind::WeightRepack);
    plan.onSourceReadComplete(memory, ReadKind::WeightRepack);
    EXPECT_EQ(weights.evictions(), (Evictions{{0, mib}}));
}

TEST(ConstantEvictionTest, SkipsSmallSharedAndOverlappingConstants) {
    const Weights weights(page + 3 * mib);
    const auto small = weights.constant(0, {page});
    const auto shared = weights.constant(page, {mib});
    const auto outer = weights.constant(page + mib, {2 * mib});
    const auto inner = weights.constant(page + 2 * mib, {mib});
    const auto model = modelReading({small, shared, shared, outer, inner});
    ConstantEvictionPlan plan(*model);

    std::vector<MemoryPtr> memories;
    for (const auto& constant : {small, shared, outer, inner}) {
        memories.push_back(memoryOf(constant));
        plan.bind(*constant, memories.back(), ReadKind::WeightRepack);
    }
    plan.finishBinding();
    for (const auto& memory : memories) {
        plan.onSourceReadComplete(memory, ReadKind::WeightRepack);
    }

    EXPECT_TRUE(weights.evictions().empty());
}

TEST(ConstantEvictionTest, SkipsAConstantTheGraphCopied) {
    const Weights weights(mib);
    const auto constant = weights.constant(0, {mib});
    const auto model = modelReading({constant});
    ConstantEvictionPlan plan(*model);
    const auto copy = std::make_shared<Memory>(dnnl::engine(dnnl::engine::kind::cpu, 0),
                                               CpuBlockedMemoryDesc(ov::element::u8, Shape{mib}));

    plan.bind(*constant, copy, ReadKind::WeightRepack);
    plan.finishBinding();
    plan.onSourceReadComplete(copy, ReadKind::WeightRepack);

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
    plan->bind(*constant, memory, ReadKind::WeightRepack);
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

TEST(ConstantEvictionTest, GraphKeepsAConstantWithTwoReaders) {
    const Weights weights(mib);
    const auto model = modelConverting(weights.constant(0, {mib / sizeof(float)}, ov::element::f32), 2);

    createGraph(model);

    EXPECT_TRUE(weights.evictions().empty());
}

#if defined(OPENVINO_ARCH_X86_64)
// x64 convolutions use blocked weights, so the plain weights of the model are always repacked.
TEST(ConstantEvictionTest, GraphEvictsConvolutionWeightsAfterTheirRepack) {
    constexpr size_t channels = 256;
    constexpr size_t size = channels * channels * 3 * 3 * sizeof(float);
    const Weights weights(size);
    const auto parameter = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{1, channels, 4, 4});
    const auto convolution =
        std::make_shared<ov::op::v1::Convolution>(parameter,
                                                  weights.constant(0, {channels, channels, 3, 3}, ov::element::f32),
                                                  ov::Strides{1, 1},
                                                  ov::CoordinateDiff{0, 0},
                                                  ov::CoordinateDiff{0, 0},
                                                  ov::Strides{1, 1});
    const auto model = std::make_shared<ov::Model>(ov::OutputVector{convolution}, ov::ParameterVector{parameter});

    createGraph(model);

    EXPECT_EQ(weights.evictions(), (Evictions{{0, size}}));
}
#endif

}  // namespace
}  // namespace ov::intel_cpu
