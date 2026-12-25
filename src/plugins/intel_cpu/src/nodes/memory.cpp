// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "memory.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "allocation_context.hpp"
#include "common/arbitrary_order_desc_creator.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "edge.h"
#include "graph.h"
#include "graph_context.h"
#include "kernels/scaled_attn/cache_spec.hpp"
#include "kernels/scaled_attn/mha_kv_cache_codec.hpp"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_state.h"
#include "node.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/input.h"
#include "nodes/memory_state_base.h"
#include "nodes/node_config.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/assign.hpp"
#include "openvino/op/read_value.hpp"
#include "openvino/runtime/internal_properties.hpp"
#include "openvino/util/container_util.hpp"
#include "proxy_mem_blk.h"
#include "scaled_attn.h"
#include "shape_inference/shape_inference_cpu.hpp"
#include "shape_inference/shape_inference_internal_dyn.hpp"
#include "shape_inference/shape_inference_pass_through.hpp"
#if defined(OPENVINO_ARCH_X86_64)
#    include "sparse_sdpa.h"
#endif
#include "transformations/cpu_opset/common/op/read_value_with_subgraph.hpp"
#include "utils/general_utils.h"

using namespace dnnl;

namespace ov::intel_cpu::node {

namespace {
class MemoryStub : public IMemory {
public:
    class MemoryBlockStub : public IMemoryBlockObserver {
        [[nodiscard]] void* getRawPtr() const noexcept override {
            return nullptr;
        }
        void setExtBuff(void* ptr, size_t size) override {
            // pass
        }
        bool resize([[maybe_unused]] size_t size) override {
            // pass
            return false;
        }
        [[nodiscard]] bool hasExtBuffer() const noexcept override {
            // pass
            return false;
        }
        void registerMemory(Memory* memPtr) override {
            // pass
        }
        void unregisterMemory(Memory* memPtr) override {
            // pass
        }
    };

    MemoryStub(dnnl::engine eng, MemoryDescPtr pMemDesc)
        : m_eng(std::move(eng)),
          m_pMemDesc(std::move(pMemDesc)),
          m_pMemoryBlock(std::make_shared<MemoryBlockStub>()) {}

    [[nodiscard]] const MemoryDesc& getDesc() const override {
        return *m_pMemDesc;
    }

    [[nodiscard]] MemoryDescPtr getDescPtr() const override {
        return m_pMemDesc;
    }

    [[nodiscard]] void* getData() const override {
        OPENVINO_THROW("Unexpected call MemoryStub::getData()");
    }

    [[nodiscard]] size_t getSize() const override {
        return 0;
    }

    [[nodiscard]] const Shape& getShape() const override {
        return m_pMemDesc->getShape();
    }

    [[nodiscard]] const VectorDims& getStaticDims() const override {
        return m_pMemDesc->getShape().getStaticDims();
    }

    void redefineDesc(MemoryDescPtr desc) override {
        m_pMemDesc = desc;
    }

    void load([[maybe_unused]] const IMemory& src,
              [[maybe_unused]] bool ftz,
              [[maybe_unused]] bool bf16saturation) const override {
        OPENVINO_THROW("Unexpected call MemoryStub::load()");
    }

    [[nodiscard]] MemoryBlockPtr getMemoryBlock() const override {
        return m_pMemoryBlock;
    }

    [[nodiscard]] dnnl::memory getPrimitive() const override {
        OPENVINO_THROW("Unexpected call MemoryStub::getPrimitive()");
    }

    void nullify() override {
        // nothing to do
    }

private:
    dnnl::engine m_eng;
    MemoryDescPtr m_pMemDesc;
    std::shared_ptr<MemoryBlockStub> m_pMemoryBlock;
};
}  // namespace

bool MemoryOutputBase::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                            std::string& errorMessage) noexcept {
    try {
        if (none_of(op->get_type_info(),
                    ov::op::v3::Assign::get_type_info_static(),
                    ov::op::v6::Assign::get_type_info_static())) {
            errorMessage = "Node is not an instance of Assign from the operation set v3 or v6.";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

MemoryOutputBase::MemoryOutputBase(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)),
      MemoryNode(op) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    // the state has to be updated at each inference, even with a constant value
    constant = ConstantType::StrictNoConst;
    if (created()) {
        context->getMemoryStatesRegister()->registerOutput(this);
    }
}

MemoryOutputBase::MemoryOutputBase(const std::string& id,
                                   const std::string& name,
                                   const std::string& type,
                                   const Shape& input_shape,
                                   const ov::element::Type& input_prc,
                                   const GraphContext::CPtr& context)
    : Node(type, {input_shape}, {}, {input_prc}, {}, name, context),
      MemoryNode(id) {
    isDynamic = input_shape.isDynamic();
    if (isDynamic) {
        shapeInference = PassThroughShapeInferFactory().makeShapeInfer();
    }
    constant = ConstantType::StrictNoConst;
    if (created()) {
        context->getMemoryStatesRegister()->registerOutput(this);
    }
}

MemoryOutputBase::~MemoryOutputBase() {
    if (inputNode) {
        inputNode->deregisterSibling(this);
    }
    context->getMemoryStatesRegister()->remove(this);
}

MemoryInputBase& MemoryOutputBase::getInputNode() {
    CPU_NODE_ASSERT(inputNode, " doesn't have sibling input");
    return *inputNode;
}

void MemoryOutputBase::getSupportedDescriptors() {}

void MemoryOutputBase::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    auto&& shape = getInputShapeAtPort(0);
    auto precision = getOriginalInputPrecisionAtPort(0);
    auto&& descCreators = ov::intel_cpu::BlockedDescCreator::getCommonCreators();

    NodeConfig config;

    PortConfig inPortConfig;
    inPortConfig.inPlace(0);
    inPortConfig.constant(false);
    inPortConfig.setMemDesc(descCreators.at(LayoutType::ncsp)->createSharedDesc(precision, shape));

    config.inConfs.push_back(std::move(inPortConfig));

    supportedPrimitiveDescriptors.emplace_back(config, impl_desc_type::unknown);
}

// Input and constant nodes are filled before the inference. Checks whether one of them writes to the memory of the
// edge, directly or through in-place nodes.
static bool isFilledBeforeInference(const EdgePtr& edge) {
    const auto parent = edge->getParent();
    if (parent->getType() == Type::Input || parent->isConstant()) {
        return true;
    }
    // MemoryInput controls the memory of its own edges
    if (parent->getType() == Type::MemoryInput) {
        return false;
    }
    const auto port = edge->getInputNum();
    if (const auto inPlacePort = parent->inPlaceOutPort(port); inPlacePort >= 0) {
        return isFilledBeforeInference(parent->getParentEdgeAt(inPlacePort));
    }
    for (size_t i = 0; i < parent->getParentEdges().size(); i++) {
        if (parent->inPlaceInputPort(i) == port && isFilledBeforeInference(parent->getParentEdgeAt(i))) {
            return true;
        }
    }
    return false;
}

void MemoryOutputBase::initOptimalPrimitiveDescriptor() {
    // Mimic the parent node memory desc to avoid extra reorder
    auto parentEdge = getParentEdgeAt(0);
    auto parent = parentEdge->getParent();
    auto* parentPd = parent->getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(parentPd,
                    parent->getTypeStr(),
                    " ",
                    parent->getName(),
                    "failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    const auto& parentConfig = parentPd->getConfig();
    auto mem_desc = parentConfig.outConfs[parentEdge->getInputNum()].getMemDesc();

    auto* selected_pd = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected_pd,
                    " failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    auto config = selected_pd->getConfig();

    // the state memory is only known when the inference starts
    const bool parentInplaceConflict =
        parent->inPlaceOutPort(parentEdge->getInputNum()) >= 0 || isFilledBeforeInference(parentEdge);

    // disable inPlace to avoid inPlace conflict and handle memory copy internally (to get room for optimizations)
    if (parentInplaceConflict) {
        config.inConfs.front().inPlace(-1);
    }
    config.inConfs.front().setMemDesc(mem_desc);
    // bypass any checks, we enforce the parent descriptor
    selected_pd->setConfig(config);
}

void MemoryOutputBase::execute(const dnnl::stream& strm) {
    runStatic(strm);
    state->commit();
}

void MemoryOutputBase::executeDynamicImpl(const dnnl::stream& strm) {
    runDynamic(strm);
    state->commit();
}

void MemoryOutputBase::assignState(const MemStatePtr& newState) {
    CPU_NODE_ASSERT(newState, " got null state");
    state = newState;
    assignExtMemory(state->output_mem(), state->internal_desc());
}

bool MemoryOutputBase::neverExecute() const {
    return false;
}

bool MemoryOutputBase::isExecutable() const {
    return true;
}

void MemoryOutputBase::registerInputNode(MemoryInputBase* node) {
    if (inputNode == node) {
        return;
    }
    if (inputNode) {
        inputNode->deregisterSibling(this);
    }
    inputNode = node;
    inputNode->registerOutputNode(this);
}

void MemoryOutputBase::deregisterSibling(MemoryInputBase* node) {
    if (node == inputNode) {
        inputNode = nullptr;
    }
}

bool MemoryOutput::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    return MemoryOutputBase::isSupportedOperation(op, errorMessage);
}

void MemoryOutput::resolveInPlaceEdges(Edge::LOOK look) {
    if (!(look & Edge::LOOK_DOWN)) {
        Node::resolveInPlaceEdges(look);
        return;
    }

    auto* selected_pd = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected_pd,
                    " failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    auto parentEdge = getParentEdgeAt(0);  // always only one parent edge

    CPU_NODE_ASSERT(any_of(parentEdge->getStatus(), Edge::Status::Uninitialized, Edge::Status::NotAllocated),
                    " Unexpected inplace resolve call to an allocated edge: ",
                    *parentEdge);

    auto memDesc = selected_pd->getConfig().inConfs.front().getMemDesc();
    memBlock = std::make_shared<ProxyMemoryBlock>();
    auto edgeMem = std::make_shared<Memory>(getEngine(), memDesc, memBlock);
    parentEdge->reuse(edgeMem);
}

void MemoryOutput::assignExtMemory(const MemoryPtr& mem, const MemoryDescPtr& memDesc) {
    assignedMem = mem;
    CPU_NODE_ASSERT(assignedMem, " assigned state has null memory ptr");

    extMemDesc = memDesc;
    CPU_NODE_ASSERT(extMemDesc, " assigned state has null base mem desc ptr");

    if (!memBlock) {
        return;
    }  // nothing to do, edge memory isn't under control
    auto inpDesc = getBaseMemDescAtInputPort(0);

    if (inpDesc->isCompatible(*extMemDesc)) {
        memBlock->setMemBlockResize(assignedMem->getMemoryBlock());
    } else {
        memBlock->reset();
    }
}

void MemoryOutput::runStatic([[maybe_unused]] dnnl::stream strm) {
    auto inputMem = getSrcMemoryAtPort(0);
    CPU_NODE_ASSERT(assignedMem, " uninitialized assigned memory");

    if (inputMem->getData() != assignedMem->getData()) {
        assignedMem->load(*inputMem, true, false);
    }
}

void MemoryOutput::runDynamic(dnnl::stream strm) {
    // first we have to resize the output memory
    auto inputMem = getSrcMemoryAtPort(0);

    CPU_NODE_ASSERT(assignedMem, " uninitialized assigned memory");

    const auto& newShape = inputMem->getShape();
    const auto& stateShape = assignedMem->getShape();

    if (stateShape.isDynamic() || stateShape.getStaticDims() != newShape.getStaticDims()) {
        CPU_NODE_ASSERT(extMemDesc, " uninitialized assigned memory");
        auto newExternDesc = extMemDesc->cloneWithNewDims(newShape.getStaticDims());
        assignedMem->redefineDesc(newExternDesc);
    }

    if (!newShape.hasZeroDims()) {  // no need to copy data for empty tensor
        runStatic(strm);
    }
}

bool MemoryOutputStub::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                            std::string& errorMessage) noexcept {
    return MemoryOutputBase::isSupportedOperation(op, errorMessage);
}

void MemoryOutputStub::runStatic(dnnl::stream strm) {
    // nothing to do
}

void MemoryOutputStub::runDynamic(dnnl::stream strm) {
    // nothing to do
}

void MemoryOutputStub::resolveInPlaceEdges(Edge::LOOK look) {
    if (!(look & Edge::LOOK_DOWN)) {
        Node::resolveInPlaceEdges(look);
        return;
    }

    auto* selected_pd = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected_pd,
                    " failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    auto parentEdge = getParentEdgeAt(0);  // always only one parent edge

    CPU_NODE_ASSERT(any_of(parentEdge->getStatus(), Edge::Status::Uninitialized, Edge::Status::NotAllocated),
                    " Unexpected inplace resolve call to an allocated edge: ",
                    *parentEdge);

    auto memDesc = selected_pd->getConfig().inConfs.front().getMemDesc();
    // make a fake memory
    auto edgeMem = std::make_shared<MemoryStub>(getEngine(), memDesc);
    parentEdge->reuse(edgeMem);
}

void MemoryOutputStub::assignExtMemory(const MemoryPtr& mem, const MemoryDescPtr& memDesc) {
    // nothing to do
}

bool MemoryInputBase::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                           std::string& errorMessage) noexcept {
    try {
        if (none_of(op->get_type_info(),
                    ov::op::v3::ReadValue::get_type_info_static(),
                    ov::op::v6::ReadValue::get_type_info_static(),
                    ov::intel_cpu::ReadValueWithSubgraph::get_type_info_static())) {
            errorMessage = "Node is not an instance of ReadValue from the operation set v3 "
                           "or v6, or is not an instance of intel_cpu::ReadValueWithSubgraph";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

MemoryInputBase::MemoryInputBase(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& ctx)
    : Input(op, ctx),
      MemoryStateNode(op) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    if (created()) {
        context->getMemoryStatesRegister()->registerInput(this);
    }
    executeHook = &MemoryInputBase::assignState;
}

MemoryInputBase::MemoryInputBase(const std::string& id,
                                 const std::string& name,
                                 const std::string& type,
                                 const Shape& output_shape,
                                 const ov::element::Type& output_prc,
                                 const GraphContext::CPtr& context,
                                 const std::optional<std::vector<Shape>>& input_shape,
                                 const std::optional<std::vector<ov::element::Type>>& input_prc,
                                 MemoryInputBase::mode mode)
    : Input(output_shape, output_prc, name, type, context),
      MemoryStateNode(id) {
    outputShapes.emplace_back(output_shape);
    addOriginalOutputPrecision(output_prc);
    if (input_shape) {
        for (const auto& inp_shape : *input_shape) {
            inputShapes.push_back(inp_shape);
            isDynamic = isDynamic || inp_shape.isDynamic();
        }
        if (isDynamic && !shapeInference) {
            shapeInference = PassThroughShapeInferFactory().makeShapeInfer();
        }
    }
    if (input_prc) {
        for (auto inp_prc : *input_prc) {
            addOriginalInputPrecision(inp_prc);
        }
    }
    if (created()) {
        context->getMemoryStatesRegister()->registerInput(this);
    }

    // this important to prevent identifying it as a const when it's on a const path
    constant = ConstantType::StrictNoConst;

    if (mode::read_value_assign == mode) {
        executeHook = &MemoryInputBase::assignState;
    } else if (mode::single_read_value == mode) {
        executeHook = &MemoryInputBase::bypassAssignState;
    } else {
        CPU_NODE_THROW("Unexpected MemoryInput mode");
    }
}

MemoryInputBase::~MemoryInputBase() {
    if (outputNode) {
        outputNode->deregisterSibling(this);
    }
    context->getMemoryStatesRegister()->remove(this);
}

MemoryOutputBase& MemoryInputBase::getOutputNode() {
    CPU_NODE_ASSERT(outputNode, " doesn't have sibling output");
    return *outputNode;
}

void MemoryInputBase::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    auto precision = getOriginalOutputPrecisionAtPort(0);
    auto&& descCreators = ov::intel_cpu::BlockedDescCreator::getCommonCreators();
    NodeConfig config;

    if (!getParentEdges().empty()) {
        for (size_t i = 0; i < getParentEdges().size(); i++) {
            const auto& inputShape = getInputShapeAtPort(i);
            auto inp_prc = getOriginalInputPrecisionAtPort(i);
            config.inConfs.emplace_back(descCreators.at(LayoutType::ncsp)->createSharedDesc(inp_prc, inputShape));
        }
    }

    const auto& outputShape = getOutputShapeAtPort(0);
    config.outConfs.emplace_back(descCreators.at(LayoutType::ncsp)->createSharedDesc(precision, outputShape),
                                 BlockedMemoryDesc::FULL_MASK,
                                 0);

    supportedPrimitiveDescriptors.emplace_back(config, impl_desc_type::unknown);
}

void MemoryInputBase::registerOutputNode(MemoryOutputBase* node) {
    if (outputNode == node) {
        return;
    }
    if (outputNode) {
        outputNode->deregisterSibling(this);
    }
    outputNode = node;
    outputNode->registerInputNode(this);
}

void MemoryInputBase::deregisterSibling(MemoryOutputBase* node) {
    if (node == outputNode) {
        outputNode = nullptr;
    }
}

bool MemoryInputBase::neverExecute() const {
    return false;
}

bool MemoryInputBase::isExecutable() const {
    return true;
}

void MemoryStatesRegister::registerInput(MemoryInputBase* node) {
    OPENVINO_ASSERT(node, "Unexpected null MemoryInput pointer");
    // in case of output already registered
    auto* sibling = getMemoryOutputByName(node->getId());
    if (sibling != nullptr) {
        node->registerOutputNode(sibling);
    }
    memory_inputs[node->getId()] = node;
}

void MemoryStatesRegister::registerOutput(MemoryOutputBase* node) {
    OPENVINO_ASSERT(node, "Unexpected null MemoryOutput pointer");
    auto* sibling = getMemoryInputByName(node->getId());
    if (sibling != nullptr) {
        node->registerInputNode(sibling);
    }
    memory_outputs[node->getId()] = node;
}

void MemoryStatesRegister::remove(MemoryNode* node) {
    if (nullptr == node) {
        return;
    }
    ov::util::erase_if(memory_inputs, [&](const InputNodesMap::value_type& it) {
        return it.second == node;
    });
    ov::util::erase_if(memory_outputs, [&](const OutputNodesMap::value_type& it) {
        return it.second == node;
    });
}

MemoryInputBase* MemoryStatesRegister::getMemoryInputByName(const std::string& name) {
    auto it = memory_inputs.find(name);
    if (it == memory_inputs.end()) {
        return nullptr;
    }
    return static_cast<MemoryInputBase*>(it->second);
}

MemoryOutputBase* MemoryStatesRegister::getMemoryOutputByName(const std::string& name) {
    auto it = memory_outputs.find(name);
    if (it == memory_outputs.end()) {
        return nullptr;
    }
    return static_cast<MemoryOutputBase*>(it->second);
}

void MemoryInputBase::assignState(MemStatePtr newState) {
    CPU_NODE_ASSERT(newState, " got null state");
    state = newState;
    assignStateHook();
}

void MemoryInputBase::prepareOutputNode() {
    if (outputNode && state) {
        outputNode->assignState(state);
    }
}

void MemoryInputBase::execute(const dnnl::stream& strm) {
    assert(executeHook && "executeHook is not initialized!");
    (this->*executeHook)();
    runStatic(strm);
}

void MemoryInputBase::executeDynamicImpl(const dnnl::stream& strm) {
    assert(executeHook && "executeHook is not initialized!");
    (this->*executeHook)();
    runDynamic(strm);
}

void MemoryInputBase::assignState() {
    getOutputNode().assignState(getAssignedState());
}

void MemoryInputBase::bypassAssignState() {
    // nothing to do
}

MemoryInput::MemoryInput(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& ctx)
    : MemoryInputBase::MemoryInputBase(op, ctx) {
    auto rvWithSubgraph = ov::as_type_ptr<ov::intel_cpu::ReadValueWithSubgraph>(op);
    if (rvWithSubgraph) {
        body = rvWithSubgraph->get_function();
        subGraph = std::make_unique<ov::intel_cpu::Graph>();
        if (isDynamic) {
            shapeInference = InternalDynShapeInferFactory().makeShapeInfer();
        }
    }
}

MemoryInput::MemoryInput(const std::string& id,
                         const std::string& name,
                         const std::string& type,
                         const Shape& output_shape,
                         const ov::element::Type& output_prc,
                         const GraphContext::CPtr& context,
                         const std::optional<std::vector<Shape>>& input_shape,
                         const std::optional<std::vector<ov::element::Type>>& input_prc,
                         std::shared_ptr<ov::Model> func,
                         mode mode)
    : MemoryInputBase::MemoryInputBase(id, name, type, output_shape, output_prc, context, input_shape, input_prc, mode),
      body(std::move(func)) {
    if (haveSubgraph()) {
        subGraph = std::make_unique<ov::intel_cpu::Graph>();
        if (isDynamic) {
            shapeInference = InternalDynShapeInferFactory().makeShapeInfer();
        }
    }
}

bool MemoryInput::needInitGraphProcessing() const {
    return !getParentEdges().empty() && getAssignedState()->is_reset_state();
}

void MemoryInput::initOptimalPrimitiveDescriptor() {
    // Mimic the child node memory desc to avoid extra reorder
    static const Type preferredTypes[] = {Type::ScaledDotProductAttention,
                                          Type::MatMul,
                                          Type::FullyConnected,
                                          Type::Convolution,
                                          Type::RNNCell,
                                          Type::RNNSeq,
                                          Type::Subgraph};

    static const Type skipTypes[] = {Type::ShapeOf};

    auto&& childEdges = getChildEdgesAtPort(0);
    EdgePtr childEdge = childEdges.front();

    if (childEdges.size() > 1) {
        // try to prioritize memory desc
        for (auto&& item : childEdges) {
            auto itemType = item->getChild()->getType();
            if (std::any_of(std::begin(skipTypes), std::end(skipTypes), [=](Type type) {
                    return type == itemType;
                })) {
                continue;
            }
            if (std::any_of(std::begin(preferredTypes), std::end(preferredTypes), [=](Type type) {
                    return type == itemType;
                })) {
                childEdge = item;
                break;
            }
        }
    }

    auto child = childEdge->getChild();
    auto* childPd = child->getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(childPd,
                    child->getTypeStr(),
                    " ",
                    child->getName(),
                    "failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    const auto& childConfig = childPd->getConfig();
    auto mem_desc = childConfig.inConfs[childEdge->getOutputNum()].getMemDesc();

    auto* selectedPd = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selectedPd,
                    " failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    auto config = selectedPd->getConfig();
    config.outConfs.front().setMemDesc(mem_desc);
    // bypass any checks, we enforce the child descriptor
    selectedPd->setConfig(config);

    if (haveSubgraph()) {
        // own Memory objects keep the descriptors and oneDNN memory of the inner nodes out of reach of outer reshapes
        constexpr auto inPlace = Input::InPlaceMode::MemoryBlock;
        std::vector<Input::InputConfig> graphInputConfig;
        for (auto&& portConfig : config.inConfs) {
            auto desc = portConfig.getMemDesc();
            graphInputConfig.emplace_back(node::Input::InputConfig{desc, inPlace});
        }

        std::vector<Input::OutputConfig> graphOutputConfig;
        for (auto&& portConfig : config.outConfs) {
            auto desc = portConfig.getMemDesc();
            graphOutputConfig.emplace_back(desc, inPlace);
        }

        // configure the inner graph to get the information about output memory descriptors
        subGraph->Init(body, context, graphInputConfig, graphOutputConfig);
    }
}

// Memory mapping / reuse for a MemoryInput <-> MemoryOutput sibling pair
//
// 1. Sibling pair and shared VariableState (double-buffer)
// ---------------------------------------------------------
//
//   MemoryInput::makeState() always creates VariableStateDoubleBuffer.
//   (MemoryInputSingle and MemoryInputSDPA use single-buffer variants
//    where input_mem() == output_mem(); commit() does not swap buffers,
//    but is still used to clear the reset-state flag.)
//
//   +--------------------------- VariableStateDoubleBuffer ---------------+
//   |  buf[0]                                               buf[1]        |
//   |                                                                     |
//   |  prime_mem()  = buf[buffer_num]                                     |
//   |  second_mem() = buf[buffer_num ^ 1]                                 |
//   |                                                                     |
//   |  input_mem()  --> prime_mem()    output_mem() --> second_mem()      |
//   |                     commit(): buffer_num ^= 1  (toggles prime)      |
//   +---------------------------------------------------------------------+
//        |  read                                             ^  write
//        v                                                   |
//   +--------------+  child edge  +--------------+  parent edge  +----------------+
//   | MemoryInput  | -----------> | Computation  | ------------> | MemoryOutput   |
//   | (ReadValue)  |              |    nodes     |               |   (Assign)     |
//   +--------------+              +--------------+               +----------------+
//        |                                                              |
//        +----------------------- sibling link ------------------------+
//                      (both share the same VariableState)
//
//
// 2. ProxyMemoryBlock edge reuse (the "reuse" this diagram describes)
// -------------------------------------------------------------------
//
//   MemoryInput::resolveInPlaceEdges (LOOK_UP):
//     Creates one ProxyMemoryBlock and wraps it in Memory for every child edge.
//     At runtime (runStatic / runDynamic):
//
//       if internDesc compatible with assignedMem.desc:
//         memBlock->setMemBlock(assignedMem->getMemoryBlock())
//         --> child edge memory IS the state buffer  (zero-copy path)
//       else:
//         memBlock->reset()
//         dst->load(*src)
//         --> child edge has its own block, data is copied from state
//
//   MemoryOutput::resolveInPlaceEdges (LOOK_DOWN):
//     Creates one ProxyMemoryBlock and wraps it in Memory for the parent edge.
//     When state is assigned (assignExtMemory):
//
//       if inpDesc compatible with extMemDesc:
//         memBlock->setMemBlockResize(assignedMem->getMemoryBlock())
//         --> parent edge memory IS the state buffer (zero-copy path)
//       else:
//         memBlock->reset()
//         assignedMem->load(*inputMem) in runStatic
//         --> parent edge has its own block, data is copied into state
//
//
// 3. MemoryInput with subgraph (ReadValueWithSubgraph)
// -----------------------------------------------------
//
//   registerToAllocationContext() wires edges so data never copies across boundaries:
//
//   outer parent edge[i]  --sharedMemFrom-->  subGraph input node[i] child edges
//   outer child  edge[i]  <--sharedMemFrom--  subGraph output node[i] parent edge
//
//   Resulting zero-copy flow (the in-place boundary nodes create own Memory objects over the memory blocks of the
//   outer edges, one per port, so the outer graph reshapes don't affect the descriptors and the oneDNN memory
//   objects cached by the subgraph nodes):
//
//   [outer parent nodes]
//          |  outer parent edge (owns memory)
//          v
//   +------------------+
//   | subGraph Input   |  (memory block shared with outer parent edge - no allocation)
//   |    nodes         |
//   +------------------+
//          |  inner edges (own memory)
//          v
//   +------------------+
//   | subGraph body    |
//   +------------------+
//          |  inner output edge (memory block shared with outer child edge - no allocation)
//          v
//   +------------------+
//   | subGraph Output  |
//   |    node          |
//   +------------------+
//          |  outer child edge (owns memory)
//          v
//   [outer child nodes]
void MemoryInput::createPrimitive() {
    if (haveSubgraph()) {
        CPU_NODE_ASSERT(getParentEdges().size() == subGraph->inputsNumber(),
                        "The number of node inputs must be equal to the number of inner graph's inputs");

        for (size_t i = 0; i < getOriginalInputsNumber(); i++) {
            auto subgraphInputNode = subGraph->getInputNodeByIndex(i);
            auto subgraphInputMemory = subgraphInputNode->getDstMemoryAtPort(0);
            subgraphMemoryPtrs.push_back(subgraphInputMemory);
        }

        subGraph->Activate();
    }

    MemoryInputBase::createPrimitive();
}

int MemoryInput::registerToAllocationContext(int offset, AllocationContext& context) {
    if (!haveSubgraph()) {
        return Node::registerToAllocationContext(offset, context);
    }

    CPU_NODE_ASSERT(getParentEdges().size() == subGraph->inputsNumber(),
                    "Number of node inputs must be equal the number of inner graph's inputs");

    for (size_t i = 0; i < subGraph->inputsNumber(); i++) {
        auto parentEdge = getParentEdgeAt(i);
        auto inputEdges = subGraph->getInputNodeByIndex(i)->getChildEdgesAtPort(0);
        for (const auto& inputEdge : inputEdges) {
            CPU_NODE_ASSERT(inputEdge->getStatus() == Edge::Status::Uninitialized,
                            "Expected Uninitialized state for edge: ",
                            *this);
            inputEdge->sharedMemFrom(parentEdge);
        }
    }

    CPU_NODE_ASSERT(subGraph->outputsNumber() <= getChildEdges().size(),
                    "Number of inner graph's outputs must be not greater than number of node outputs");

    for (size_t i = 0; i < subGraph->outputsNumber(); i++) {
        auto childEdge = getChildEdgeAt(i);
        auto outputEdge = subGraph->getOutputNodeByIndex(i)->getParentEdgeAt(0);
        CPU_NODE_ASSERT(outputEdge->getStatus() == Edge::Status::Uninitialized,
                        "Expected Uninitialized state for edge: ",
                        *outputEdge);
        outputEdge->sharedMemFrom(childEdge);
    }

    return subGraph->RegisterToAllocationContext(offset, context);
}

void MemoryInput::runDynamic([[maybe_unused]] dnnl::stream strm) {
    auto assignedMem = getAssignedState()->input_mem();

    CPU_NODE_ASSERT(assignedMem, " assigned state has null memory ptr");

    CPU_NODE_ASSERT(memBlock, " has uninitialized memory block.");

    // check whether we can share memory block
    const auto& shape = assignedMem->getShape();
    const bool hasZeroDims = shape.hasZeroDims();
    const bool processInitGraph = needInitGraphProcessing();
    const auto& stateDims = shape.getStaticDims();

    if (hasZeroDims && !processInitGraph) {
        // fast track as we don't really need to share memory and transfer any data for empty tensors
        memBlock->reset();
        redefineOutputMemory(0, stateDims);
        return;
    }

    auto dst = getDstMemoryAtPort(0);
    auto currentOutputDesc = dst->getDescPtr();

    auto internDesc = currentOutputDesc->isDefined() && (currentOutputDesc->getShape().getStaticDims() == stateDims)
                          ? currentOutputDesc
                          : getBaseMemDescAtOutputPort(0)->cloneWithNewDims(stateDims, hasZeroDims);

    if (internDesc->isCompatible(assignedMem->getDesc())) {
        memBlock->setMemBlock(assignedMem->getMemoryBlock());
    } else {
        memBlock->reset();
    }

    MemoryPtr src = assignedMem;  // declare src memory
    if (processInitGraph) {
        if (haveSubgraph()) {
            // put PrepareParams into runDynamic, because init graph is not called each time.
            for (size_t i = 0; i < getOriginalInputsNumber(); i++) {
                // since the external and internal descriptors are compatible, we may pass the descriptor.
                // Redefine only on changes: redefinition drops the oneDNN memory object cached by the consumers,
                // which don't rebind it unless their input shapes change.
                const auto& srcDesc = getSrcMemoryAtPort(i)->getDescPtr();
                if (!subgraphMemoryPtrs[i]->getDesc().isCompatible(*srcDesc)) {
                    subgraphMemoryPtrs[i]->redefineDesc(srcDesc);
                }
            }

            subGraph->ResetInferCount();
            subGraph->Infer();
            // depending on the memory sharing solution, we can return here if the memory is substituted from the
            // external graph or override the src pointer with the memory pointer pointing to the subgraph output
            // memory
            CPU_NODE_ASSERT(subGraph->outputsNumber() == 1, "has unexpected number of outputs");
            src = subGraph->getOutputNodeByIndex(0)->getSrcMemoryAtPort(0);
        } else {
            src = getSrcMemoryAtPort(0);
        }
    }

    // reshape output
    const auto& newDims = src->getStaticDims();
    redefineOutputMemory(0, newDims);

    // copy data when necessary
    if (src->getData() != dst->getData()) {
        dst->load(*src, true, false);
    }
}

void MemoryInput::runStatic([[maybe_unused]] dnnl::stream strm) {
    auto assignedMem = getAssignedState()->input_mem();

    CPU_NODE_ASSERT(assignedMem, "assigned state has null memory ptr");

    const auto& stateDims = assignedMem->getStaticDims();
    const auto& expectedDims = getBaseMemDescAtOutputPort(0)->getShape().getStaticDims();
    CPU_NODE_ASSERT(expectedDims == stateDims,
                    "unexpected state shape: ",
                    vec2str(stateDims),
                    ", while the expected shape: ",
                    vec2str(expectedDims));

    auto internDesc = getBaseMemDescAtOutputPort(0);

    CPU_NODE_ASSERT(memBlock, "has uninitialized memory block.");

    if (internDesc->isCompatible(assignedMem->getDesc())) {
        memBlock->setMemBlock(assignedMem->getMemoryBlock());
    } else {
        memBlock->reset();
    }

    const bool processInitGraph = needInitGraphProcessing();
    MemoryPtr src = assignedMem;  // declare src memory
    if (processInitGraph) {
        if (haveSubgraph()) {
            subGraph->ResetInferCount();
            subGraph->Infer();

            CPU_NODE_ASSERT(subGraph->outputsNumber() == 1, "has unexpected number of outputs");
            src = subGraph->getOutputNodeByIndex(0)->getSrcMemoryAtPort(0);
        } else {
            src = getSrcMemoryAtPort(0);
        }
    }

    // copy data when necessary
    auto dst = getDstMemoryAtPort(0);
    if (src->getData() != dst->getData()) {
        dst->load(*src, true, false);
    }
}

void MemoryInput::resolveInPlaceEdges(Edge::LOOK look) {
    if (!(look & Edge::LOOK_UP)) {
        ov::intel_cpu::node::Input::resolveInPlaceEdges(look);
        return;
    }

    auto* selected_pd = getSelectedPrimitiveDescriptor();
    CPU_NODE_ASSERT(selected_pd,
                    "failed getSelectedPrimitiveDescriptor() call, preferable primitive descriptor is not set");

    auto memDesc = selected_pd->getConfig().outConfs.front().getMemDesc();
    memBlock = std::make_shared<ProxyMemoryBlock>();

    for (auto&& edge : getChildEdgesAtPort(0)) {  // always only one child port
        CPU_NODE_ASSERT(any_of(edge->getStatus(), Edge::Status::Uninitialized, Edge::Status::NotAllocated),
                        "Unexpected inplace resolve call to an allocated edge: ",
                        *edge);

        auto edgeMem = std::make_shared<Memory>(getEngine(), memDesc, memBlock);
        edge->reuse(edgeMem);
    }
}

MemStatePtr MemoryInput::makeState() const {
    // assume ov::Tensor is always dense
    auto original_desc =
        std::make_shared<CpuBlockedMemoryDesc>(getOriginalOutputPrecisionAtPort(0), outputShapes.at(0));

    auto mem_desc = getBaseMemDescAtOutputPort(0);
    const auto& eng = getEngine();

    auto state_name = getId();

    // Remove suffix with pair ID. Internal information.
    auto suffix_idx = state_name.find("/id=");
    if (suffix_idx != std::string::npos) {
        state_name = state_name.substr(0, suffix_idx);
    }

    return std::make_shared<VariableStateDoubleBuffer>(state_name,
                                                       std::make_shared<Memory>(eng, mem_desc),
                                                       std::make_shared<Memory>(eng, mem_desc),
                                                       original_desc);
}

std::shared_ptr<ov::Model> MemoryInput::getSubGraph() {
    return body;
}

bool MemoryInput::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    return MemoryInputBase::isSupportedOperation(op, errorMessage);
}

MemoryInputSDPA::MemoryInputSDPA(const std::string& id,
                                 const std::string& name,
                                 const std::string& type,
                                 const Shape& output_shape,
                                 const ov::element::Type& output_prc,
                                 const GraphContext::CPtr& context,
                                 const std::optional<std::vector<Shape>>& input_shape,
                                 const std::optional<std::vector<ov::element::Type>>& input_prc,
                                 const std::shared_ptr<ScaledDotProductAttention>& sdpaNode)
    : MemoryInputBase(id, name, type, output_shape, output_prc, context, input_shape, input_prc),
      m_sdpaNode(sdpaNode) {}

void MemoryInputSDPA::createPrimitive() {
    MemoryInputBase::createPrimitive();
    // determine the output node idx
    auto memDesc = getBaseMemDescAtOutputPort(0);
    auto sdpaNode = m_sdpaNode.lock();
    for (auto&& edge : getChildEdgesAtPort(0)) {  // always only one child port
        auto node = edge->getChild();
        if (node == sdpaNode) {
            m_child_port_idx = edge->getOutputNum();
            break;
        }
    }
    CPU_NODE_ASSERT(m_child_port_idx != -1, getName(), " should be connected to SDPA node.");
}

void MemoryInputSDPA::assignStateHook() {
    auto currentState = getAssignedState();
    auto sdpaNode = m_sdpaNode.lock();
    CPU_NODE_ASSERT(sdpaNode, "SDPA node is not available");
    auto sdpaState = std::dynamic_pointer_cast<VariableStateKVcache>(currentState);
    CPU_NODE_ASSERT(sdpaState, "Unexpected state type: ", currentState->get_name());
    sdpaNode->assignState(sdpaState, m_child_port_idx);
}

MemStatePtr MemoryInputSDPA::makeState() const {
    // assume ov::Tensor is always dense
    auto original_desc =
        std::make_shared<CpuBlockedMemoryDesc>(getOriginalOutputPrecisionAtPort(0), outputShapes.at(0));

    auto mem_desc = getBaseMemDescAtOutputPort(0);

    auto state_name = getId();

    // Remove suffix with pair ID. Internal information.
    auto suffix_idx = state_name.find("/id=");
    if (suffix_idx != std::string::npos) {
        state_name = state_name.substr(0, suffix_idx);
    }

    auto node = m_sdpaNode.lock();
    // retrieve the internal precision and axis order from the SDPA node
    CPU_NODE_ASSERT(node, "SDPA node is not available");
    // SDPA port convention: K = inputNumber - 2, V = inputNumber - 1.
    const auto sdpa_inputs = node->getOriginalInputsNumber();
    const bool is_key = static_cast<size_t>(m_child_port_idx) == sdpa_inputs - 2;
    auto kv_precision = is_key ? node->getKeyCachePrecision() : node->getValueCachePrecision();
    ov::intel_cpu::CacheSpec quant_param;
    if (kv_precision == ov::element::u8 || kv_precision == ov::element::u4) {
        quant_param = is_key ? node->getKeySpec() : node->getValueSpec();
    }

    VectorDims order = {2, 0, 1, 3};
    if (!node->getKVCacheOrder().empty()) {
        order = node->getKVCacheOrder();
    }

    // For TurboQuant codecs, internal cache hidden dim is packed byte size per head record,
    // not the original head_dim. Model-space output still uses head_dim.
    auto internal_shape = outputShapes.at(0);
    const auto& qp = is_key ? node->getKeySpec() : node->getValueSpec();
    if (qp.alg == ov::internal::CacheQuantAlgorithm::TURBO) {
        auto min_dims = internal_shape.getMinDims();
        auto max_dims = internal_shape.getMaxDims();
        const auto head_dim = static_cast<int>(max_dims.back());
        const auto packed =
            ov::Extensions::Cpu::XARCH::turboq_head_bytes(head_dim, static_cast<int>(qp.precision.bitwidth()));
        min_dims.back() = packed;
        max_dims.back() = packed;
        internal_shape = Shape(min_dims, max_dims);
    }

    auto internal_desc = ArbitraryOrderDescCreator(order).createSharedDesc(kv_precision, internal_shape);

    return std::make_shared<VariableStateKVcache>(state_name, original_desc, internal_desc, quant_param);
}

void MemoryInputSDPA::runStatic(dnnl::stream strm) {
    // nothing to do
}

void MemoryInputSDPA::runDynamic([[maybe_unused]] dnnl::stream strm) {
    auto currentState = getAssignedState();
    auto sdpaState = std::dynamic_pointer_cast<VariableStateKVcache>(currentState);
    // For TBQ, internal cache has packed hidden dim but downstream shape inference
    // expects the original model head_dim. Report model-space dims here; the SDPA executor
    // reads the packed cache directly via m_k_state->internal_state_mem(), bypassing this output.
    const auto& base_shape = getBaseMemDescAtOutputPort(0)->getShape();
    const bool is_tbq = sdpaState && sdpaState->get_spec().alg == ov::internal::CacheQuantAlgorithm::TURBO;

    if (currentState->is_reset_state()) {
        if (getParentEdges().empty()) {
            auto newShape = MemoryDescUtils::makeDummyShape(base_shape, 0);
            redefineOutputMemory({newShape.getStaticDims()});
        } else {
            auto inpMem = getSrcMemoryAtPort(0);
            redefineOutputMemory({inpMem->getStaticDims()});
        }
    } else {
        auto stateMem = currentState->input_mem();
        CPU_NODE_ASSERT(stateMem,
                        "Internal state mem id: ",
                        currentState->get_name(),
                        " is empty, node name: ",
                        getName());

        if (is_tbq) {
            auto dims = stateMem->getStaticDims();
            dims.back() = base_shape.getDims().back();
            redefineOutputMemory({dims});
        } else {
            redefineOutputMemory({stateMem->getStaticDims()});
        }
    }
}

void MemoryInputSDPA::resolveInPlaceEdges(Edge::LOOK look) {
    if (!getParentEdges().empty()) {
        ov::intel_cpu::node::Input::resolveInPlaceEdges(look);
    } else {
        auto memDesc = getBaseMemDescAtOutputPort(0);
        for (auto&& edge : getChildEdgesAtPort(0)) {  // always only one child port
            CPU_NODE_ASSERT(any_of(edge->getStatus(), Edge::Status::Uninitialized, Edge::Status::NotAllocated),
                            " Unexpected inplace resolve call to an allocated edge: ",
                            *edge);

            auto edgeMem = std::make_shared<MemoryStub>(getEngine(), memDesc);
            edge->reuse(edgeMem);
        }
    }
}

#if defined(OPENVINO_ARCH_X86_64)
MemoryInputSparseSDPA::MemoryInputSparseSDPA(const std::string& id,
                                             const std::string& name,
                                             const std::string& type,
                                             const Shape& output_shape,
                                             const ov::element::Type& output_prc,
                                             const GraphContext::CPtr& context,
                                             const std::optional<std::vector<Shape>>& input_shape,
                                             const std::optional<std::vector<ov::element::Type>>& input_prc,
                                             const std::shared_ptr<SparseSDPA>& sparseNode)
    : MemoryInputSDPA(id, name, type, output_shape, output_prc, context, input_shape, input_prc, nullptr),
      m_sparseNode(sparseNode) {}

void MemoryInputSparseSDPA::createPrimitive() {
    // MemoryInputSDPA::createPrimitive() looks for the (absent) SDPA node
    MemoryInputBase::createPrimitive();  // NOLINT(bugprone-parent-virtual-call): skips MemoryInputSDPA on purpose
    auto sparseNode = m_sparseNode.lock();
    for (auto&& edge : getChildEdgesAtPort(0)) {  // always only one child port
        if (edge->getChild() == sparseNode) {
            m_sparse_port_idx = edge->getOutputNum();
            break;
        }
    }
    CPU_NODE_ASSERT(m_sparse_port_idx != -1, getName(), " should be connected to SparseSDPA node.");
}

void MemoryInputSparseSDPA::assignStateHook() {
    auto currentState = getAssignedState();
    auto sparseNode = m_sparseNode.lock();
    CPU_NODE_ASSERT(sparseNode, "SparseSDPA node is not available");
    auto kvState = std::dynamic_pointer_cast<VariableStateKVcache>(currentState);
    CPU_NODE_ASSERT(kvState, "Unexpected state type: ", currentState->get_name());
    sparseNode->assignState(kvState, m_sparse_port_idx);
}

MemStatePtr MemoryInputSparseSDPA::makeState() const {
    // assume ov::Tensor is always dense
    auto original_desc =
        std::make_shared<CpuBlockedMemoryDesc>(getOriginalOutputPrecisionAtPort(0), outputShapes.at(0));

    auto state_name = getId();
    // Remove suffix with pair ID. Internal information.
    auto suffix_idx = state_name.find("/id=");
    if (suffix_idx != std::string::npos) {
        state_name = state_name.substr(0, suffix_idx);
    }

    auto node = m_sparseNode.lock();
    CPU_NODE_ASSERT(node, "SparseSDPA node is not available");
    const auto sparse_inputs = node->getOriginalInputsNumber();
    // port convention: K = inputNumber - 2, V = inputNumber - 1, both cached in the same precision
    CPU_NODE_ASSERT(any_of(static_cast<size_t>(m_sparse_port_idx), sparse_inputs - 2, sparse_inputs - 1),
                    getName(),
                    " is connected to an unexpected port of SparseSDPA: ",
                    m_sparse_port_idx);
    const bool is_key = m_sparse_port_idx == static_cast<int>(sparse_inputs - 2);
    const auto& spec = is_key ? node->getKeySpec() : node->getValueSpec();
    auto internal_desc =
        ArbitraryOrderDescCreator(SparseSDPA::getKVCacheOrder()).createSharedDesc(spec.precision, outputShapes.at(0));

    // the quantization parameters matter for a compressed cache only
    ov::intel_cpu::CacheSpec quant_param;
    if (SparseSDPA::isQuantizedCache(spec)) {
        quant_param = spec;
    }
    return std::make_shared<VariableStateKVcacheBHLS>(state_name, original_desc, internal_desc, quant_param);
}
#endif

MemoryInputSingle::MemoryInputSingle(const std::string& id,
                                     const std::string& name,
                                     const std::string& type,
                                     const Shape& output_shape,
                                     const ov::element::Type& output_prc,
                                     const GraphContext::CPtr& context,
                                     const std::optional<std::vector<Shape>>& input_shape,
                                     const std::optional<std::vector<ov::element::Type>>& input_prc,
                                     std::shared_ptr<ov::Model> func)
    : MemoryInput(id,
                  name,
                  type,
                  output_shape,
                  output_prc,
                  context,
                  input_shape,
                  input_prc,
                  std::move(func),
                  MemoryInputBase::mode::single_read_value) {}

MemStatePtr MemoryInputSingle::makeState() const {
    // assume ov::Tensor is always dense
    auto original_desc =
        std::make_shared<CpuBlockedMemoryDesc>(getOriginalOutputPrecisionAtPort(0), outputShapes.at(0));

    auto mem_desc = getBaseMemDescAtOutputPort(0);
    const auto& eng = getEngine();

    auto state_name = getId();

    // Remove suffix with pair ID. Internal information.
    auto suffix_idx = state_name.find("/id=");
    if (suffix_idx != std::string::npos) {
        state_name = state_name.substr(0, suffix_idx);
    }

    return std::make_shared<VariableStateSingleBuffer>(state_name,
                                                       std::make_shared<Memory>(eng, mem_desc),
                                                       original_desc);
}

void MemoryInputSingle::runStatic(dnnl::stream strm) {
    MemoryInput::runStatic(strm);
    if (needInitGraphProcessing()) {
        // since there is no corresponding MemoryOutput node, we need to update the state here
        auto result = getDstMemoryAtPort(0);  // only one output port
        auto stateMem = getAssignedState()->output_mem();
        CPU_NODE_ASSERT(stateMem, " state memory has nullptr");
        if (result->getData() != stateMem->getData()) {
            stateMem->load(*result, true, false);
        }
    }
    getAssignedState()->commit();  // since we don't use MemoryOutput, commit must be called to change the reset state
}

void MemoryInputSingle::runDynamic(dnnl::stream strm) {
    MemoryInput::runDynamic(strm);
    if (needInitGraphProcessing()) {
        // since there is no corresponding MemoryOutput node, we need to update the state here
        auto result = getDstMemoryAtPort(0);  // only one output port
        auto state = getAssignedState();
        auto stateMem = state->output_mem();
        CPU_NODE_ASSERT(stateMem, " state memory has nullptr");

        const auto& newShape = result->getShape();
        const auto& stateShape = stateMem->getShape();

        if (stateShape.isDynamic() || stateShape.getStaticDims() != newShape.getStaticDims()) {
            auto extMemDesc = state->internal_desc();
            auto newExternDesc = extMemDesc->cloneWithNewDims(newShape.getStaticDims());
            stateMem->redefineDesc(newExternDesc);
        }

        if (result->getData() != stateMem->getData()) {
            stateMem->load(*result, true, false);
        }
    }
    getAssignedState()->commit();  // since we don't use MemoryOutput, commit must be called to change the reset state
}

bool MemoryInputSingle::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                             std::string& errorMessage) noexcept {
    return MemoryInput::isSupportedOperation(op, errorMessage);
}

}  // namespace ov::intel_cpu::node
