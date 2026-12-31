// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "tile.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <vector>

#include "common/cpu_memcpy.h"
#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/tile.hpp"
#include "openvino/util/common_util.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "utils/ngraph_utils.hpp"

namespace ov::intel_cpu::node {

bool Tile::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (!ov::is_type<ov::op::v0::Tile>(op)) {
            errorMessage = "Only opset1 Tile operation is supported.";
            return false;
        }
        if (op->get_input_partial_shape(TILE_REPEATS).is_dynamic()) {
            errorMessage = "Only static shape is supported for tile repeats input.";
            return false;
        }
        if (!isDynamicNgraphNode(op) && !ov::is_type<ov::op::v0::Constant>(op->get_input_node_ptr(TILE_REPEATS))) {
            errorMessage = "Only constant 'Repeats' input is supported with static shapes.";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

Tile::Tile(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    if (ov::is_type<ov::op::v0::Constant>(op->get_input_node_ptr(TILE_REPEATS))) {
        constMap[TILE_REPEATS] = true;
        repeats = originRepeats =
            ov::as_type<const ov::op::v0::Constant>(op->get_input_node_ptr(TILE_REPEATS))->cast_vector<size_t>();
        while (repeats.size() < getInputShapeAtPort(TILE_INPUT).getRank()) {
            repeats.insert(repeats.begin(), 1LU);
        }
    }
}

void Tile::getSupportedDescriptors() {
    const auto& vec_to_string = [](const std::vector<size_t>& vec) -> std::string {
        return "[" + ov::util::join(vec);
    };
    if (getParentEdges().size() != 2) {
        CPU_NODE_THROW("has incorrect number of input edges. "
                       "Expected: 2, Actual: ",
                       getParentEdges().size());
    }
    if (getChildEdges().empty()) {
        CPU_NODE_THROW("has no output edges.");
    }
    const auto& dstDims0 = getOutputShapeAtPort(0).getDims();
    for (size_t i = 1LU; i < outputShapes.size(); i++) {
        const auto& dstDims = getOutputShapeAtPort(i).getDims();
        if (dstDims.size() != dstDims0.size()) {
            CPU_NODE_THROW("has output edges 0 and ",
                           i,
                           " with different ranks: ",
                           dstDims0.size(),
                           " and ",
                           dstDims.size());
        }
        for (size_t j = 0; j < dstDims0.size(); j++) {
            if (dstDims0[j] != dstDims[j]) {
                CPU_NODE_THROW("has output edges 0 and ",
                               i,
                               " with different dims: ",
                               vec_to_string(dstDims0),
                               " and ",
                               vec_to_string(dstDims));
            }
        }
    }
    if (constMap[TILE_REPEATS] && getInputShapeAtPort(TILE_INPUT).getRank() > getOutputShapeAtPort(0).getRank()) {
        CPU_NODE_THROW(
            " has incorrect input/output data shape rank. Input shape rank cannot be more than output shape rank. "
            "Actual input shape size: ",
            getInputShapeAtPort(TILE_INPUT).getRank(),
            ", output shape size: ",
            getOutputShapeAtPort(0).getRank());
    }

    if (!isDynamicNode()) {
        needPrepareParamsVar = true;
    }
}

void Tile::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    supportedPrimitiveDescriptors = getSupportedConfigs(this, outputShapes.size());
}

bool Tile::needPrepareParams() const {
    return needPrepareParamsVar;
}

void Tile::prepareParams() {
    if (!constMap[TILE_REPEATS]) {
        const auto& repeatsMem = getParentEdgeAt(TILE_REPEATS)->getMemory();

        const auto* repeatsData = repeatsMem.getDataAs<const int32_t>();
        originRepeats.assign(repeatsData, repeatsData + repeatsMem.getStaticDims()[0]);

        repeats.assign(std::max(originRepeats.size(), getInputShapeAtPort(TILE_INPUT).getRank()), 1LU);
        const size_t offset = repeats.size() - originRepeats.size();
        for (size_t i = 0LU; i < originRepeats.size(); i++) {
            repeats[i + offset] = originRepeats[i];
        }
    }

    auto srcBlockedDims =
        getBlockedDims(getBaseMemDescAtInputPort(TILE_INPUT), getParentEdgeAt(TILE_INPUT)->getMemory().getStaticDims());
    auto dstBlockedDims = getBlockedDims(getBaseMemDescAtOutputPort(0), getChildEdgeAt(0)->getMemory().getStaticDims());

    optimizedCase = prepareOptimizedParams(this, srcBlockedDims, dstBlockedDims);
}

bool Tile::needShapeInfer() const {
    needPrepareParamsVar = true;
    if (inputShapesModified()) {
        return true;
    }
    if (!constMap[TILE_REPEATS]) {
        if (originRepeats.empty()) {
            return true;
        }
        const auto* repeatsData = getSrcDataAtPortAs<const int32_t>(TILE_REPEATS);
        for (size_t i = 0LU; i < originRepeats.size(); i++) {
            if (originRepeats[i] != static_cast<size_t>(repeatsData[i])) {
                return true;
            }
        }
    }
    needPrepareParamsVar = false;
    return false;
}

void Tile::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

void Tile::execute(const dnnl::stream& strm) {
    if (optimizedCase) {
        optimizedExecute(getSrcMemoryAtPort(TILE_INPUT), getDstMemoryAtPort(0), context->getCpuParallel());
    } else {
        plainExecute(strm);
    }
}

void Tile::plainExecute([[maybe_unused]] const dnnl::stream& strm) {
    const auto& srcMemory = getParentEdgeAt(TILE_INPUT)->getMemory();

    const auto* src_ptr = srcMemory.getDataAs<const uint8_t>();
    auto* dst_ptr = getDstDataAtPortAs<uint8_t>(0);
    const size_t dataSize = srcMemory.getDesc().getPrecision().size();

    // dims in the order they are stored in memory, the same as in prepareParams()
    auto inDims = getBlockedDims(getBaseMemDescAtInputPort(TILE_INPUT), srcMemory.getStaticDims());
    const auto outDims = getBlockedDims(getBaseMemDescAtOutputPort(0), getChildEdgeAt(0)->getMemory().getStaticDims());

    while (inDims.size() < outDims.size()) {
        inDims.insert(inDims.begin(), 1);
    }

    const auto stride = calculateDenseStrides(inDims);

    size_t outSize = 1;
    for (const auto dim : outDims) {
        outSize *= dim;
    }

    if (outSize == 0) {
        return;
    }

    // the last dim is contiguous in memory, so the input position is found once per output row and the copy is repeated
    const size_t inRowSize = inDims.back() * dataSize;
    const size_t outRowSize = outDims.back() * dataSize;
    context->getCpuParallel()->parallel_for(outSize / outDims.back(), [&](size_t row) {
        size_t rest = row;
        size_t i = 0;

        for (int d = static_cast<int>(outDims.size()) - 2; d >= 0; d--) {
            const size_t position = rest % outDims[d];
            rest = rest / outDims[d];
            i += (position % inDims[d]) * stride[d];
        }

        const auto* src_row = src_ptr + i * dataSize;
        auto* dst_row = dst_ptr + row * outRowSize;
        for (size_t offset = 0; offset < outRowSize; offset += inRowSize) {
            cpu_memcpy(dst_row + offset, src_row, inRowSize);
        }
    });
}

bool Tile::created() const {
    return getType() == Type::Tile;
}

}  // namespace ov::intel_cpu::node
