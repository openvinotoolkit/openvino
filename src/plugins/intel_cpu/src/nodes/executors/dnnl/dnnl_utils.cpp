// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_utils.hpp"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <unordered_map>

#include "cache/multi_cache.h"
#include "cpu_memory.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/common/reorder_prim.h"
#include "nodes/executors/executor.hpp"
#include "nodes/reorder.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "thread_pool_imp.hpp"
#include "weights_cache.hpp"

namespace ov::intel_cpu::utils {

std::shared_ptr<dnnl::memory> prepareSparseWeightsMemory(const DnnlMemoryDescPtr& srcWeightDesc,
                                                         const DnnlMemoryDescPtr& dstWeightDesc,
                                                         const MemoryCPtr& weightsMem,
                                                         const ExecutorContext::CPtr& context) {
    auto srcMemory = dnnl::memory(srcWeightDesc->getDnnlDesc(),
                                  context->getEngine(),
                                  weightsMem->getData());
    auto dstMemory = std::make_shared<dnnl::memory>(dstWeightDesc->getDnnlDesc(), context->getEngine());
    auto reorder = getReorderPrim(context->getRuntimeCache(),
                                  context->getEngine(),
                                  srcMemory.get_desc(),
                                  dstMemory->get_desc());
    OPENVINO_ASSERT(reorder, "No sparse weights reorder available");
    reorder.execute(make_stream(context->getEngine(), context->getThreadPool()),
                    {{DNNL_ARG_FROM, srcMemory}, {DNNL_ARG_TO, *dstMemory}});
    return dstMemory;
}

MemoryPtr prepareWeightsMemory(const DnnlMemoryDescPtr& srcWeightDesc,
                               const DnnlMemoryDescPtr& dstWeightDesc,
                               const MemoryCPtr& weightsMem,
                               const ExecutorContext::CPtr& context,
                               const bool needShiftSignedToUnsigned) {
    const auto privateWeightCache = context->getPrivateWeightCache();
    OPENVINO_ASSERT(privateWeightCache, "privateWeightCache is nullptr");

    return prepareWeightsMemory(srcWeightDesc,
                                dstWeightDesc,
                                weightsMem,
                                context->getEngine(),
                                context->getRuntimeCache(),
                                context->getWeightsCache(),
                                privateWeightCache,
                                context->getThreadPool(),
                                needShiftSignedToUnsigned);
}

MemoryPtr prepareWeightsMemory(const DnnlMemoryDescPtr& srcWeightDesc,
                               const DnnlMemoryDescPtr& dstWeightDesc,
                               const MemoryCPtr& weightsMem,
                               const dnnl::engine& eng,
                               const MultiCachePtr& rtCache,
                               const WeightsSharing::Ptr& globalWeightCache,
                               const std::shared_ptr<std::unordered_map<std::string, MemoryPtr>>& privateWeightCache,
                               const std::shared_ptr<ThreadPool>& threadPool,
                               bool needShiftSignedToUnsigned) {
    const auto format = dstWeightDesc->serializeFormat();
    if (privateWeightCache) {
        auto itr = privateWeightCache->find(format);
        if (privateWeightCache->end() != itr) {
            return itr->second;
        }
    }

    // https://oneapi-src.github.io/oneDNN/dev_guide_int8_computations.html?highlight=128#inputs-of-the-same-type-s8
    const auto src_wdt = srcWeightDesc->getPrecision();
    const auto dst_wdt = dstWeightDesc->getPrecision();
    const bool shiftSignedToUnsigned = needShiftSignedToUnsigned && src_wdt.is_integral_number() &&
                                       src_wdt.is_signed() && dst_wdt.is_integral_number() && !dst_wdt.is_signed();

    auto create = [&]() {
        if (shiftSignedToUnsigned) {
            assert(src_wdt.bitwidth() == dst_wdt.bitwidth());

            // prevent reorderData from doing conversion
            Memory srcMemory{eng, srcWeightDesc->cloneWithNewPrecision(dst_wdt), weightsMem->getData()};
            MemoryPtr _ptr = std::make_shared<Memory>(eng, dstWeightDesc);
            node::Reorder::reorderData(srcMemory, *_ptr, rtCache, threadPool);

            // do shift
            auto count = _ptr->getSize() / _ptr->getDesc().getPrecision().size();
            if (dst_wdt == ov::element::u8) {
                auto* data = _ptr->getDataAs<uint8_t>();
                for (size_t i = 0; i < count; i++) {
                    data[i] = data[i] + 128;
                }
            } else if (dst_wdt == ov::element::u4) {
                auto* data = _ptr->getDataAs<uint8_t>();
                for (size_t i = 0; i < count; i++) {
                    auto low = (data[i] & 0xF) + 8;
                    auto high = (data[i] >> 4) + 8;
                    data[i] = (high << 4) | (low & 0xF);
                }
            } else {
                OPENVINO_THROW("Unsupported data type for shiftting sign to unsign");
            }
            return _ptr;
        }

        Memory srcMemory{eng, srcWeightDesc, weightsMem->getData()};
        MemoryPtr _ptr = std::make_shared<Memory>(eng, dstWeightDesc);
        node::Reorder::reorderData(srcMemory, *_ptr, rtCache, threadPool);

        return _ptr;
    };

    MemoryPtr ptr;
    if (globalWeightCache && dnnl::memory::format_kind::blocked == dstWeightDesc->getDnnlDesc().get_format_kind()) {
        // The signed-to-unsigned shift changes the produced data, so it must be part of the key.
        const auto key = DnnlExtensionUtils::computeWeightsStringHash(weightsMem, srcWeightDesc, dstWeightDesc) +
                         (shiftSignedToUnsigned ? "_shift" : "");
        ptr = MemoryPtr(*globalWeightCache->findOrCreate(key, create));
    } else {
        ptr = create();
    }

    if (privateWeightCache) {
        (*privateWeightCache)[format] = ptr;
    }

    return ptr;
}

bool isNonNegativeI8(const IMemory& mem) {
    OPENVINO_ASSERT(mem.getDesc().getPrecision() == ov::element::i8, "isNonNegativeI8 expects i8 memory");
    const auto* data = mem.getDataAs<const int8_t>();
    const size_t count = mem.getShape().getElementsCount();
    return std::all_of(data, data + count, [](int8_t value) {
        return value >= 0;
    });
}

}  // namespace ov::intel_cpu::utils
