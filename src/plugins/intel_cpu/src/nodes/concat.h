// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "cpu_types.h"
#include "edge.h"
#include "graph_context.h"
#include "node.h"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu::node {

class Concat : public Node {
public:
    Concat(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;
    void getSupportedDescriptors() override;
    void initSupportedPrimitiveDescriptors() override;
    void initOptimalPrimitiveDescriptor() override;
    void selectOptimalPrimitiveDescriptor() override;
    [[nodiscard]] bool created() const override;
    void execute(const dnnl::stream& strm) override;
    void executeDynamicImpl(const dnnl::stream& strm) override {
        execute(strm);
    }
    void resolveInPlaceEdges(Edge::LOOK look) override;

    [[nodiscard]] ov::element::Type getRuntimePrecision() const override;

    [[nodiscard]] bool neverExecute() const override;
    [[nodiscard]] bool isExecutable() const override;
    [[nodiscard]] bool needPrepareParams() const override;
    void prepareParams() override;
    // TODO: Move to base Node class when more nodes support fuse convert
    bool supportConvertFusion() const {
        return supportFuseConvert;
    }

    static void copyData(const uint8_t* src, uint8_t* dst, size_t size, [[maybe_unused]] size_t l1Size) {
#if defined(__GNUC__)
        // Heuristic:
        // memcpy works generally faster for data sizes not
        // exceeding L1 cache.
        if (l1Size > 0 && size > l1Size && size >= sizeof(uint32_t)) {
            // The code below performs data copying: dst[e] = src[e]
            // and uses a workaround to make GNU compilers optimize it
            uint8_t* ptro = dst;
            const uint8_t* ptri = src;
            // head part: bytes before 4 byte-align's address
            const size_t headPart = sizeof(uint32_t) - reinterpret_cast<uintptr_t>(ptro) % sizeof(uint32_t);

            // main part: bytes in 4 byte-align
            const size_t mainPart = (size - headPart) / sizeof(uint32_t);
            // tail part: bytes after 4 byte-align
            const size_t tailPart = size - headPart - (mainPart * sizeof(uint32_t));
            // copy head part
            for (size_t e = 0; e < headPart; ++e) {
                *ptro = *ptri;
                ++ptro;
                ++ptri;
            }
            // copy main part
            std::memcpy(ptro, ptri, mainPart * sizeof(uint32_t));
            ptro += mainPart * sizeof(uint32_t);
            ptri += mainPart * sizeof(uint32_t);
            // copy tail part
            for (size_t e = 0; e < tailPart; ++e) {
                *ptro = *ptri;
                ++ptro;
                ++ptri;
            }
        } else {
            std::memcpy(dst, src, size);
        }
#else
        std::memcpy(dst, src, size);
#endif
    }

private:
    size_t axis = 0;
    size_t reorderedAxis = 0;
    bool canBeInPlace = false;
    bool canOptimizeNspc = false;
    bool canOptimize1DCase = false;
    void execRef();
    void execWithFuseConvert();  // Handle FP16 to FP32 conversion
    static size_t inverseOrder(const VectorDims& order, size_t axis);
    void execNspcSpecCase();
    void exec1DCase();
    std::vector<VectorDims> inputStrides;
    std::vector<size_t> nelemToCopy;  // byte moved in each iter
    size_t nelemTotal = 0;
    std::vector<size_t> dstOffset;  // dst offset for each input
    std::vector<const uint8_t*> srcPtrs;
    bool hasOuterLoop = false;
    ov::element::Type inputPrecision = ov::element::f32;
    ov::element::Type outputPrecision = ov::element::f32;
    bool canExecRef = false;
    bool supportFuseConvert = true;  // support FP16 to FP32 conversion
    bool doFuseConvert = false;      // whether to perform FP16 to FP32 conversion
    static constexpr size_t MAX_RANK_REF = 6;
    dnnl::primitive prim;
};

}  // namespace ov::intel_cpu::node
