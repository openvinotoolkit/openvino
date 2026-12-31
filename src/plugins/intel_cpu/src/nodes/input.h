// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <node.h>

#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <openvino/op/constant.hpp>
#include <string>

#include "cpu_memory.h"
#include "cpu_shape.h"
#include "edge.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "openvino/core/node.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::node {

class Input : public Node {
public:
    [[nodiscard]] bool updatesDependOnInputsOnly() const override {
        // not for the derived memory input nodes: their output shapes follow the state
        return any_of(getType(), Type::Input, Type::Output);
    }

    enum class InPlaceMode : uint8_t {
        None,          // not in-place
        MemoryObject,  // in-place, reuse the outer edge's Memory object
        MemoryBlock,   // in-place, own Memory object per port over the outer edge's memory block
    };

    struct InputConfig {
        MemoryDescPtr desc;
        InPlaceMode inPlace = InPlaceMode::None;
    };

    struct OutputConfig {
        OutputConfig() = default;
        OutputConfig(bool useParentMemoryDesc_, InPlaceMode inPlace_)
            : useParentMemoryDescForOutput(useParentMemoryDesc_),
              inPlace(inPlace_) {}

        OutputConfig(MemoryDescPtr desc_, InPlaceMode inPlace_) : desc(std::move(desc_)), inPlace(inPlace_) {}

        // @todo better to use memory desc with any layout and undefined precision
        MemoryDescPtr desc = nullptr;
        bool useParentMemoryDescForOutput = false;
        InPlaceMode inPlace = InPlaceMode::None;
    };

    Input(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    Input(const Shape& shape,
          const ov::element::Type& prc,
          const std::string& name,
          const std::string& type,
          const GraphContext::CPtr& context);

    Input(const MemoryDescPtr& memDesc,
          const std::string& name,
          const std::string& type,
          const GraphContext::CPtr& context);

    Input(const MemoryPtr& mem, const std::string& name, const std::string& type, const GraphContext::CPtr& context);

    Input(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context, const InputConfig& config);

    Input(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context, const OutputConfig& config);

    void getSupportedDescriptors() override;
    void initSupportedPrimitiveDescriptors() override;
    void initOptimalPrimitiveDescriptor() override;
    void selectOptimalPrimitiveDescriptor() override;
    void createPrimitive() override;
    bool created() const override;
    void resolveInPlaceEdges(Edge::LOOK look) override;

    void withMeanImage();
    MemoryCPtr getMemoryPtr() const;

    void execute(const dnnl::stream& strm) override {}
    void executeDynamicImpl(const dnnl::stream& strm) override {}

    bool neverExecute() const override {
        return true;
    }
    bool isExecutable() const override {
        return false;
    }

    bool needShapeInfer() const override {
        return false;
    }
    bool needPrepareParams() const override {
        return false;
    }

private:
    void cloneBlobIfRequired();
    void initSupportedPdDefault();
    void initSupportedPdFromMemDesc();

    std::shared_ptr<ov::op::v0::Constant> m_constOp;
    MemoryCPtr memoryPtr;
    bool isMeanImage = false;
    MemoryDescPtr extMemDesc = nullptr;
    bool m_useParentMemoryDescForOutput = false;
    InPlaceMode m_inPlaceMode = InPlaceMode::None;
};

}  // namespace ov::intel_cpu::node
