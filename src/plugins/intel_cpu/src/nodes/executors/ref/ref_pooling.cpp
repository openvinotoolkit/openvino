// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ref_pooling.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>

#include "cpu_parallel.hpp"
#include "cpu_types.h"
#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/executors/pooling.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/util/attr_types.hpp"

namespace ov::intel_cpu {
namespace {

bool isPlanarF32(const MemoryDesc& desc) {
    const auto* blocked = dynamic_cast<const BlockedMemoryDesc*>(&desc);
    return blocked != nullptr && desc.getPrecision() == ov::element::f32 && desc.getShape().getRank() == 4 &&
           blocked->getOrder() == VectorDims{0, 1, 2, 3};
}

bool isDense(const BlockedMemoryDesc& desc) {
    const auto& dims = desc.getShape().getStaticDims();
    const auto& strides = desc.getStrides();
    const auto& offsets = desc.getOffsetPaddingToData();
    if (desc.getBlockDims() != dims || desc.getOffsetPadding() != 0 || strides.size() != dims.size() ||
        std::any_of(offsets.begin(), offsets.end(), [](size_t offset) {
            return offset != 0;
        })) {
        return false;
    }
    size_t stride = 1;
    for (size_t axis = dims.size(); axis-- > 0;) {
        if (dims[axis] > 1 && strides[axis] != stride) {
            return false;
        }
        stride *= dims[axis];
    }
    return true;
}

bool supportsAttrs(const PoolingAttrs& attrs) {
    const auto positivePair = [](const auto& values) {
        return values.size() == 2 && values[0] > 0 && values[1] > 0;
    };
    return attrs.algorithm == Algorithm::PoolingAvg && attrs.rounding == op::RoundingType::CEIL_TORCH &&
           !attrs.exclude_pad && attrs.postOps.empty() && positivePair(attrs.kernel) && positivePair(attrs.stride) &&
           positivePair(attrs.dilation) && attrs.data_pad_begin.size() == 2 && attrs.data_pad_end.size() == 2;
}

struct AvgPoolWindow {
    ptrdiff_t start;
    ptrdiff_t begin;
    ptrdiff_t end;
    ptrdiff_t divisor;
};

AvgPoolWindow getAvgPoolWindow(const PoolingAttrs& attrs, size_t axis, size_t output, size_t input) {
    const auto start = static_cast<ptrdiff_t>(output) * attrs.stride[axis] - attrs.data_pad_begin[axis];
    const auto dilation = attrs.dilation[axis];
    const auto kernel = attrs.kernel[axis];
    const auto inputEnd = static_cast<ptrdiff_t>(input);
    // Convert an exclusive coordinate limit to a kernel tap index, clamped to the window.
    const auto tapAtOrAfter = [&](ptrdiff_t limit) {
        return limit > start ? std::min(kernel, 1 + (limit - start - 1) / dilation) : 0;
    };
    return {start, tapAtOrAfter(0), tapAtOrAfter(inputEnd), tapAtOrAfter(inputEnd + attrs.data_pad_end[axis])};
}

class RefPoolingExecutor final : public Executor {
public:
    RefPoolingExecutor(std::shared_ptr<const PoolingRuntimeParams> runtime, const ExecutorContext::CPtr& context)
        : m_runtime(std::move(runtime)),
          m_parallel(context->getCpuParallel()) {}

    bool update(const MemoryArgs& memory) override {
        if (memory.size() != 2 || !memory.contains(ARG_SRC) || !memory.contains(ARG_DST) ||
            !supportsAttrs(m_runtime->attrs)) {
            return false;
        }
        const auto& src = memory.at(ARG_SRC);
        const auto& dst = memory.at(ARG_DST);
        for (const auto& mem : {src, dst}) {
            if (!mem || !mem->isDefined() || !isPlanarF32(mem->getDesc()) ||
                !isDense(dynamic_cast<const BlockedMemoryDesc&>(mem->getDesc()))) {
                return false;
            }
        }
        const auto& in = src->getStaticDims();
        const auto& out = dst->getStaticDims();
        return in[0] == out[0] && in[1] == out[1];
    }

    void execute(const MemoryArgs& memory) override {
        const auto& srcMemory = memory.at(ARG_SRC);
        const auto& dstMemory = memory.at(ARG_DST);
        const auto& poolingAttrs = m_runtime->attrs;
        const auto& in = srcMemory->getStaticDims();
        const auto& out = dstMemory->getStaticDims();
        const auto* src = srcMemory->getDataAs<const float>();
        auto* dst = dstMemory->getDataAs<float>();
        // Resolve current handles before checking for overlap: requests can rebind buffers without a shape change.
        const auto srcAddress = reinterpret_cast<std::uintptr_t>(src);
        const auto dstAddress = reinterpret_cast<std::uintptr_t>(dst);
        OPENVINO_ASSERT(srcAddress <= dstAddress ? dstAddress - srcAddress >= srcMemory->getSize()
                                                 : srcAddress - dstAddress >= dstMemory->getSize(),
                        "Reference Pooling requires separate input and output buffers");

        m_parallel->parallel_for3d(out[0], out[1], out[2], [&](size_t n, size_t c, size_t h) {
            const auto y = getAvgPoolWindow(poolingAttrs, 0, h, in[2]);
            const auto channel = n * out[1] + c;
            const auto* srcPlane = src + channel * in[2] * in[3];
            auto* dstRow = dst + (channel * out[2] + h) * out[3];
            for (size_t w = 0; w < out[3]; ++w) {
                const auto x = getAvgPoolWindow(poolingAttrs, 1, w, in[3]);
                float sum = 0;
                for (auto ky = y.begin; ky < y.end; ++ky) {
                    const auto* srcRow = srcPlane + (y.start + ky * poolingAttrs.dilation[0]) * in[3];
                    for (auto kx = x.begin; kx < x.end; ++kx) {
                        sum += srcRow[x.start + kx * poolingAttrs.dilation[1]];
                    }
                }
                // Include taps in the explicit padded extent, not the implicit extension used for ceil rounding.
                const auto divisor = static_cast<float>(y.divisor) * static_cast<float>(x.divisor);
                dstRow[w] = divisor != 0 ? sum / divisor : 0.F;
            }
        });
    }

    // This executor has no graph scratchpad or NUMA-owned memory to migrate.
    void moveMemToNumaNode(int /*numaID*/) override {}

    [[nodiscard]] impl_desc_type implType() const override {
        return impl_desc_type::ref_any;
    }

private:
    const std::shared_ptr<const PoolingRuntimeParams> m_runtime;
    const std::shared_ptr<CpuParallel> m_parallel;
};

}  // namespace

bool supportsRefPooling(const executor::Config<PoolingExecutorAttrs>& config) {
    const auto& descs = config.descs;
    return config.attrs.runtime && config.attrs.runtime->requestedImpl == impl_desc_type::ref_any &&
           supportsAttrs(config.attrs.runtime->attrs) && descs.size() == 2 && descs.contains(ARG_SRC) &&
           descs.contains(ARG_DST) && isPlanarF32(*descs.at(ARG_SRC)) && isPlanarF32(*descs.at(ARG_DST));
}

ExecutorPtr makeRefPoolingExecutor(const PoolingExecutorAttrs& attrs,
                                   const MemoryArgs& /*memory*/,
                                   const ExecutorContext::CPtr& context) {
    return std::make_shared<RefPoolingExecutor>(attrs.runtime, context);
}

}  // namespace ov::intel_cpu
