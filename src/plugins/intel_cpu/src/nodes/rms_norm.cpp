// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rms_norm.h"

#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>

#include "cpu_memory.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "node.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "ov_ops/rms.hpp"
#include "shape_inference/custom/rms_norm.hpp"
#include "utils/general_utils.h"
#ifdef OPENVINO_ARCH_X86_64
#    include "cpu/x64/cpu_isa_traits.hpp"
#    include "cpu_parallel.hpp"
#    include "kernels/x64/rms_kernel.hpp"
#    include "nodes/kernels/x64/jit_kernel_base.hpp"
#elif defined(OPENVINO_ARCH_ARM64)
#    include "cpu_parallel.hpp"
#    include "nodes/kernels/aarch64/rms_kernel.hpp"
#    include "openvino/core/type/float16.hpp"
#endif

#include <string>
#include <vector>

using namespace dnnl::impl;

namespace ov::intel_cpu::node {

struct RMSNormKey {
    ov::element::Type precision;
    ov::element::Type scale_precision;
    size_t data_size;
    size_t scale_size;
    float eps;
    [[nodiscard]] size_t hash() const;
    bool operator==(const RMSNormKey& rhs) const;
};

size_t RMSNormKey::hash() const {
    size_t seed = 0;
    seed = hash_combine(seed, precision.hash());
    seed = hash_combine(seed, scale_precision.hash());
    seed = hash_combine(seed, data_size);
    seed = hash_combine(seed, scale_size);
    seed = hash_combine(seed, eps);

    return seed;
}

bool RMSNormKey::operator==(const RMSNormKey& rhs) const {
    auto retVal = precision == rhs.precision && scale_precision == rhs.scale_precision && data_size == rhs.data_size &&
                  scale_size == rhs.scale_size && eps == rhs.eps;

    return retVal;
}

#if defined(OPENVINO_ARCH_X86_64)
static std::shared_ptr<kernel::JitKernelBase> createJitKernel(const kernel::jit_rms_compile_params& param) {
    std::shared_ptr<kernel::JitKernelBase> res;

    if (ov::with_cpu_x86_avx512_core()) {
        res = std::make_shared<kernel::jit_rms_kernel<dnnl::impl::cpu::x64::avx512_core>>(param);
    } else if (ov::with_cpu_x86_avx2()) {
        res = std::make_shared<kernel::jit_rms_kernel<dnnl::impl::cpu::x64::avx2>>(param);
    }

    if (res) {
        res->create_kernel();
    }

    return res;
}

static void execJitKernel(const std::shared_ptr<kernel::JitKernelBase>& ker,
                          const uint8_t* src,
                          uint8_t* dst,
                          const uint8_t* scale) {
    kernel::jit_rms_call_args call_args{src, scale, dst};
    (*ker)(&call_args);
}

struct RMSNorm::RMSNormExecutor : public RMSNorm::Executor {
    RMSNormExecutor(ov::element::Type precision,
                    ov::element::Type scale_precision,
                    size_t data_size,
                    size_t scale_size,
                    float eps)
        : m_precision(precision) {
        kernel::jit_rms_compile_params jcp;
        jcp.src_prc = precision;
        jcp.dst_prc = precision;
        jcp.data_size = data_size;
        jcp.scale_size = scale_size;
        // The kernel loads the gain at its own precision (f32, or bf16/f16 without a prior conversion).
        jcp.scale_prc = scale_precision;
        jcp.eps = eps;
        m_kernel = createJitKernel(jcp);
    }
    void execute(const std::vector<MemoryPtr>& inputs,
                 const MemoryPtr output,
                 const CpuParallelPtr& cpu_parallel) override {
        static constexpr float identity_scale = 1.0F;
        auto* src = inputs[0]->getDataAs<uint8_t>();
        auto* dst = output->getDataAs<uint8_t>();
        // With a bf16/f16 gain this points at elements of that type; the kernel reads it at jcp.scale_prc.
        const auto* scale = inputs.size() > 1 ? inputs[1]->getDataAs<const uint8_t>()
                                              : reinterpret_cast<const uint8_t*>(&identity_scale);

        const auto& src_strides = inputs[0]->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& dst_strides = output->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& shape = inputs[0]->getStaticDims();
        const auto src_stride = src_strides[src_strides.size() - 2] * m_precision.size();
        const auto dst_stride = dst_strides[dst_strides.size() - 2] * m_precision.size();
        auto n = shape_size(shape) / shape[shape.size() - 1];
        cpu_parallel->parallel_for(n, [&](size_t i) {
            execJitKernel(m_kernel, src + i * src_stride, dst + i * dst_stride, scale);
        });
    }

private:
    ov::element::Type m_precision;
    std::shared_ptr<kernel::JitKernelBase> m_kernel;
};
#elif defined(OPENVINO_ARCH_ARM64)
struct RMSNorm::RMSNormExecutor : public RMSNorm::Executor {
    RMSNormExecutor(ov::element::Type precision,
                    ov::element::Type scale_precision,
                    size_t data_size,
                    size_t scale_size,
                    float eps)
        : m_precision(precision),
          m_data_size(data_size),
          m_scale_size(scale_size),
          m_eps(eps) {
        OPENVINO_ASSERT(any_of(precision, ov::element::f32, ov::element::f16),
                        "RMSNorm on ARM64 supports only f32 and f16, got ",
                        precision);
        OPENVINO_ASSERT(scale_precision == ov::element::f32,
                        "RMSNorm on ARM64 expects an f32 gain, got ",
                        scale_precision);
        OPENVINO_ASSERT(data_size != 0);
    }
    void execute(const std::vector<MemoryPtr>& inputs,
                 const MemoryPtr output,
                 const CpuParallelPtr& cpu_parallel) override {
        if (m_precision == ov::element::f16) {
            execute_typed<ov::float16>(inputs, output, cpu_parallel);
        } else {
            execute_typed<float>(inputs, output, cpu_parallel);
        }
    }

private:
    template <typename T>
    void execute_typed(const std::vector<MemoryPtr>& inputs,
                       const MemoryPtr& output,
                       const CpuParallelPtr& cpu_parallel) {
        static constexpr float identity_scale = 1.0F;
        const auto* src = inputs[0]->getDataAs<const T>();
        auto* dst = output->getDataAs<T>();
        const auto* scale = inputs.size() > 1 ? inputs[1]->getDataAs<float>() : &identity_scale;

        const auto& src_strides = inputs[0]->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& dst_strides = output->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& shape = inputs[0]->getStaticDims();
        const auto src_stride = src_strides[src_strides.size() - 2];
        const auto dst_stride = dst_strides[dst_strides.size() - 2];
        auto n = shape_size(shape) / shape[shape.size() - 1];
        cpu_parallel->parallel_for(n, [&](size_t i) {
            kernel::rms_norm_row(src + i * src_stride, dst + i * dst_stride, scale, m_data_size, m_scale_size, m_eps);
        });
    }

    ov::element::Type m_precision;
    size_t m_data_size;
    size_t m_scale_size;
    float m_eps;
};
#endif  // OPENVINO_ARCH_X86_64 || OPENVINO_ARCH_ARM64

RMSNorm::RMSNorm(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, RMSNormShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    const auto rms = ov::as_type_ptr<const ov::op::internal::RMS>(op);
    m_eps = static_cast<float>(rms->get_epsilon());
}

void RMSNorm::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }
    auto precision = getOriginalInputPrecisionAtPort(0);
#if defined(OPENVINO_ARCH_ARM64)
    if (none_of(precision, ov::element::f32, ov::element::f16)) {
        precision = ov::element::f32;
    }
#else
    if (none_of(precision, ov::element::f32, ov::element::bf16, ov::element::f16)) {
        precision = ov::element::f32;
    }
#endif

    auto impl_type = [&]() {
        if (ov::with_cpu_x86_avx512_core()) {
            return impl_desc_type::jit_avx512;
        }
        if (ov::with_cpu_x86_avx2()) {
            return impl_desc_type::jit_avx2;
        }
        return impl_desc_type::ref;
    }();

    std::vector<PortConfigurator> inPortConfigs{{LayoutType::ncsp, precision}};
    if (getOriginalInputsNumber() > 1) {
        // A bf16/f16 gain is consumed natively by the kernel (no f32 conversion on that edge). A single-element
        // gain is one value, so it keeps the f32 port: a conversion there saves nothing.
        auto scale_precision = getOriginalInputPrecisionAtPort(1);
#if defined(OPENVINO_ARCH_X86_64)
        const auto& scale_shape = getInputShapeAtPort(1);
        const bool native_scale = any_of(scale_precision, ov::element::bf16, ov::element::f16) &&
                                  scale_shape.isStatic() && shape_size(scale_shape.getStaticDims()) > 1;
#else
        // the ARM64 kernel reads an f32 gain
        constexpr bool native_scale = false;
#endif
        inPortConfigs.emplace_back(LayoutType::ncsp, native_scale ? scale_precision : ov::element::f32);
    }
    addSupportedPrimDesc(inPortConfigs, {{LayoutType::ncsp, precision}}, impl_type);
}

void RMSNorm::createPrimitive() {
    // use the selected precision: initSupportedPrimitiveDescriptors may fall back to f32
    auto precision = getSrcMemoryAtPort(0)->getDesc().getPrecision();
    auto data_dims = getSrcMemoryAtPort(0)->getDescWithType<BlockedMemoryDesc>()->getBlockDims();
    size_t data_size = data_dims[data_dims.size() - 1];
    size_t scale_size = getOriginalInputsNumber() > 1
                            ? shape_size(getSrcMemoryAtPort(1)->getDescWithType<BlockedMemoryDesc>()->getBlockDims())
                            : 1;

    const auto scale_precision =
        getOriginalInputsNumber() > 1 ? getSrcMemoryAtPort(1)->getDesc().getPrecision() : ov::element::f32;
    RMSNormKey key = {precision, scale_precision, data_size, scale_size, m_eps};

    auto builder = [&]([[maybe_unused]] const RMSNormKey& key) -> std::shared_ptr<Executor> {
#if defined(OPENVINO_ARCH_X86_64) || defined(OPENVINO_ARCH_ARM64)
        return std::make_shared<RMSNormExecutor>(precision, scale_precision, data_size, scale_size, m_eps);
#else
        return nullptr;
#endif
    };

    auto cache = context->getParamsCache();
    auto result = cache->getOrCreate(key, builder);
    OPENVINO_ASSERT(result.first, "RMSNorm Executor creation fails with precision " + precision.to_string());
    m_executor = result.first;
}

void RMSNorm::execute([[maybe_unused]] const dnnl::stream& strm) {
    auto orginInputNumber = getOriginalInputsNumber();
    std::vector<MemoryPtr> inputs(orginInputNumber);

    for (size_t i = 0; i < orginInputNumber; i++) {
        inputs[i] = getSrcMemoryAtPort(i);
    }

    m_executor->execute(inputs, getDstMemoryAtPort(0), context->getCpuParallel());
}

bool RMSNorm::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        const auto rms = ov::as_type_ptr<const ov::op::internal::RMS>(op);
        if (rms) {
#if defined(OPENVINO_ARCH_X86_64)
            if (!ov::with_cpu_x86_avx2()) {
                errorMessage = "RMSNorm needs avx2+.";
                return false;
            }
#elif !defined(OPENVINO_ARCH_ARM64)
            errorMessage = "RMSNorm is supported only on x64 and ARM64.";
            return false;
#endif
            // check the last dimension of data
            auto data_pshape = op->input_value(0).get_partial_shape();
            if (data_pshape.rank().is_dynamic()) {
                errorMessage = "RMSNorm data rank is not static.";
                return false;
            }
            const auto& data_rank = op->get_input_partial_shape(0).rank().get_length();
            if (data_rank <= 1) {
                errorMessage = "RMSNorm data rank must be greater than 1.";
                return false;
            }
            if (data_pshape[data_rank - 1].is_dynamic()) {
                errorMessage = "RMSNorm last dimension of data is not static.";
                return false;
            }
            if (data_pshape[data_rank - 1].get_length() == 0) {
                errorMessage = "RMSNorm last dimension of data is zero.";
                return false;
            }

            // check scale
            if (op->get_input_size() > 1) {
                if (op->get_input_partial_shape(1).is_dynamic()) {
                    errorMessage = "RMSNorm scale shape is not static.";
                    return false;
                }
                auto scale_pshape = op->get_input_partial_shape(1);
                if (scale_pshape.rank().get_length() > 1) {
                    for (int64_t i = 0; i < scale_pshape.rank().get_length() - 1; i++) {
                        if (scale_pshape[i] != 1) {
                            errorMessage = "RMSNorm scale shape must be [1,..., N].";
                            return false;
                        }
                    }
                }
                // the RMS output has the data shape, so a scale that broadcasts the data cannot be fused
                const auto scale_rank = scale_pshape.rank().get_length();
                if (scale_rank > data_rank || (scale_rank > 0 && scale_pshape[scale_rank - 1] != 1 &&
                                               scale_pshape[scale_rank - 1] != data_pshape[data_rank - 1])) {
                    errorMessage = "RMSNorm scale must not broadcast the data shape.";
                    return false;
                }
            }
        } else {
            errorMessage = "Only RMSNorm operation is supported";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

}  // namespace ov::intel_cpu::node
