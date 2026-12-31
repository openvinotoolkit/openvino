// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "embedding_bag_offsets.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <set>
#include <string>
#include <vector>

#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "nodes/embedding_bag.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/enum_names.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/embeddingbag_offsets.hpp"
#include "openvino/op/embeddingbag_offsets_sum.hpp"
#include "openvino/op/util/embeddingbag_offsets_base.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu::node {

bool EmbeddingBagOffset::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                              std::string& errorMessage) noexcept {
    try {
        const auto embBagOffsetSumOp = ov::as_type_ptr<const ov::op::v3::EmbeddingBagOffsetsSum>(op);
        const auto embBagOffsetOp = ov::as_type_ptr<const ov::op::v15::EmbeddingBagOffsets>(op);
        if (!embBagOffsetSumOp && !embBagOffsetOp) {
            errorMessage =
                "Node is not an instance of the v3::EmbeddingBagOffsetsSum or v15::EmbeddingBagOffsets operation.";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

EmbeddingBagOffset::EmbeddingBagOffset(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)),
      EmbeddingBag(op, 3LU, 1LU, 4LU, 3LU) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    auto offsets_op = ov::as_type_ptr<ov::op::util::EmbeddingBagOffsetsBase>(op);
    if (offsets_op) {
        using OpReduction = ov::op::util::EmbeddingBagOffsetsBase::Reduction;
        switch (offsets_op->get_reduction()) {
        case OpReduction::SUM:
            _reduction = Reduction::SUM;
            break;
        case OpReduction::MEAN:
            _reduction = Reduction::MEAN;
            break;
        default:
            CPU_NODE_THROW("EmbeddingBagOffsets does not support reduction mode: ",
                           ov::as_string(offsets_op->get_reduction()));
        }
    }
    CPU_NODE_ASSERT(getInputShapeAtPort(INDICES_IDX).getRank() == 1UL, "has indices data with invalid rank.");

    CPU_NODE_ASSERT(getInputShapeAtPort(OFFSETS_IDX).getRank() == 1UL, "offsets data has invalid rank.");
}

void EmbeddingBagOffset::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    static const std::set<ov::element::Type> supportedPrecisions = {ov::element::f32,
                                                                    ov::element::i8,
                                                                    ov::element::u8,
                                                                    ov::element::i32};

    auto inDataPrecision = getOriginalInputPrecisionAtPort(EMB_TABLE_IDX);
    if (any_of(inDataPrecision, ov::element::bf16, ov::element::f16)) {
        inDataPrecision = ov::element::f32;
    }
    if (!supportedPrecisions.empty()) {
        if (supportedPrecisions.find(inDataPrecision) == supportedPrecisions.end()) {
            CPU_NODE_THROW("has unsupported precision: ", inDataPrecision.get_type_name());
        }
    } else {
        static const std::set<ov::element::Type> defaultSupportedPrecisions = {ov::element::f32,
                                                                               ov::element::i8,
                                                                               ov::element::u8,
                                                                               ov::element::i32};
        if (defaultSupportedPrecisions.find(inDataPrecision) == defaultSupportedPrecisions.end()) {
            CPU_NODE_THROW("has unsupported precision: ", inDataPrecision.get_type_name());
        }
    }

    std::vector<PortConfigurator> inDataConfigurators({{LayoutType::ncsp, inDataPrecision},
                                                       {LayoutType::ncsp, ov::element::i32},
                                                       {LayoutType::ncsp, ov::element::i32}});
    if (inputShapes.size() > DEFAULT_INDEX_IDX) {
        inDataConfigurators.emplace_back(LayoutType::ncsp, ov::element::i32);
    }
    if (inputShapes.size() > PER_SAMPLE_WEIGHTS_IDX) {
        inDataConfigurators.emplace_back(LayoutType::ncsp, inDataPrecision);
    }

    addSupportedPrimDesc(inDataConfigurators, {{LayoutType::ncsp, inDataPrecision}}, impl_desc_type::ref_any);
}

void EmbeddingBagOffset::prepareParams() {
    const auto& indicesDims = getParentEdgeAt(INDICES_IDX)->getMemory().getStaticDims();
    if (_withWeights) {
        CPU_NODE_ASSERT(getParentEdgeAt(PER_SAMPLE_WEIGHTS_IDX)->getMemory().getStaticDims() == indicesDims,
                        "must have equal shapes for indices and per_sample_weights inputs.");
    }
    _indicesLen = indicesDims[0];
    _offsetsLen = getParentEdgeAt(OFFSETS_IDX)->getMemory().getStaticDims()[0];
    EmbeddingBag::prepareParams(getParentEdgeAt(EMB_TABLE_IDX)->getMemory().getStaticDims());
}

void EmbeddingBagOffset::initFromInputs() {
    indicesData_ = getSrcDataAtPortAs<const int>(INDICES_IDX);
    offsetsData_ = getSrcDataAtPortAs<const int>(OFFSETS_IDX);

    if (getParentEdges().size() > DEFAULT_INDEX_IDX && *getSrcDataAtPortAs<const int>(DEFAULT_INDEX_IDX) != -1) {
        defaultIndices_ = getSrcDataAtPortAs<const int>(DEFAULT_INDEX_IDX);
    }
}

void EmbeddingBagOffset::getIndices(size_t embIndex,
                                    const int*& indices,
                                    size_t& size,
                                    size_t& weightsIdx,
                                    bool& withWeight) {
    CPU_NODE_ASSERT(embIndex < _offsetsLen, "Invalid embedding bag index.");
    CPU_NODE_ASSERT(static_cast<size_t>(offsetsData_[embIndex]) < _indicesLen, "Offset value exceeds indices size.");

    indices = nullptr;
    size = 0LU;
    withWeight = _withWeights;

    if (embIndex == _offsetsLen - 1LU) {
        size = _indicesLen - offsetsData_[embIndex];
    } else {
        // Guard against non-monotonic offsets: a decrease would underflow size_t
        CPU_NODE_ASSERT(offsetsData_[embIndex + 1LU] >= offsetsData_[embIndex],
                        "Offsets must be monotonically non-decreasing: offsets[",
                        embIndex + 1LU,
                        "]=",
                        offsetsData_[embIndex + 1LU],
                        " < offsets[",
                        embIndex,
                        "]=",
                        offsetsData_[embIndex]);
        size = offsetsData_[embIndex + 1LU] - offsetsData_[embIndex];
    }

    if (size != 0LU) {
        indices = indicesData_ + offsetsData_[embIndex];
    } else {
        // Empty or default bag
        withWeight = false;
        if (defaultIndices_) {
            indices = defaultIndices_;
            size = 1LU;
        }
        return;
    }

    if (withWeight) {
        weightsIdx = offsetsData_[embIndex];
    }
}

void EmbeddingBagOffset::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool EmbeddingBagOffset::neverExecute() const {
    return getSelectedPrimitiveDescriptor()->hasZeroInputDimsAtPort(0);
}

bool EmbeddingBagOffset::isExecutable() const {
    return !isInputTensorAtPortEmpty(0);
}

void EmbeddingBagOffset::execute([[maybe_unused]] const dnnl::stream& strm) {
    const auto* srcData = getSrcDataAtPortAs<const uint8_t>(0);
    const uint8_t* weightsData = nullptr;
    if (_withWeights) {
        weightsData = getSrcDataAtPortAs<const uint8_t>(PER_SAMPLE_WEIGHTS_IDX);
    }

    const auto& inputMem = getParentEdgeAt(0)->getMemory();
    EmbeddingBag::execute(srcData,
                          weightsData,
                          inputMem.getDesc().getPrecision(),
                          inputMem.getStaticDims(),
                          getDstMemoryAtPort(0));
}

bool EmbeddingBagOffset::created() const {
    return getType() == Type::EmbeddingBagOffsets;
}

}  // namespace ov::intel_cpu::node
