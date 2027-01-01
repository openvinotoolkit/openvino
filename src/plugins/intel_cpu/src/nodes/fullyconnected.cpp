// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fullyconnected.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/cpu_memcpy.h"
#include "config.h"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "edge.h"
#include "executors/memory_arguments.hpp"
#include "fake_quantize.h"
#include "graph_context.h"
#include "input.h"
#include "memory_desc/blocked_memory_desc.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "node.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_factory.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/node_config.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "openvino/runtime/threading/cpu_message.hpp"
#include "ov_ops/fully_connected.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "ov_ops/fully_connected_quantized.hpp"
#include "ov_ops/fully_connected_quantized_legacy.hpp"
#include "post_ops.hpp"
#include "shape_inference/custom/fullyconnected.hpp"
#include "transformations/utils/utils.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"
#if defined(OPENVINO_ARCH_X86_64)
#    include "transformations/rt_info/disable_precision_conversion.hpp"
#    include "utils/precision_support.h"
#endif
#if defined(OV_CPU_WITH_KLEIDIAI)
#    include "nodes/executors/kleidiai/kleidiai_mm.hpp"
#    include "openvino/core/shape.hpp"
#    include "utils/arm_isa_support.h"
#endif
#if defined(OV_CPU_WITH_ACL)
#    include <functional>

#    include "nodes/executors/common/common_utils.hpp"
#endif

using namespace dnnl;
using namespace ov::element;

namespace ov::intel_cpu::node {

ov::element::TypeVector FullyConnected::getSupportedCompressedWeightsTypes() {
    using ov::element::Type_t;

    bool useMatmulPrim = false;
    CPU_DEBUG_CAP_ENABLE(useMatmulPrim = getEnvBool("OV_CPU_ENABLE_DNNL_MAMTUL_FOR_FC");)

    if (useMatmulPrim) {
        return {Type_t::u8, Type_t::i8};
    }
#if defined(OPENVINO_ARCH_X86_64)
    return {Type_t::u8,
            Type_t::i8,
            Type_t::u4,
            Type_t::i4,
            Type_t::nf4,
            Type_t::f4e2m1,
            Type_t::u2,
            Type_t::u3,
            Type_t::f8e4m3,
            Type_t::f8e5m2};
#elif defined(OV_CPU_WITH_KLEIDIAI)
    // Symmetric weight-only compression uses i4. Asymmetric groupwise
    // compression exported by Optimum uses u4 weights plus u4 zero-points.
    return {Type_t::i8, Type_t::i4, Type_t::u4};
#else
    return {};
#endif
}

ov::element::TypeVector FullyConnected::getSupportedCompressedActivationsTypes() {
    using ov::element::Type_t;

    bool useMatmulPrim = false;
    CPU_DEBUG_CAP_ENABLE(useMatmulPrim = getEnvBool("OV_CPU_ENABLE_DNNL_MAMTUL_FOR_FC");)

    if (useMatmulPrim) {
        return {Type_t::f32, Type_t::f16};
    }
#if defined(OPENVINO_ARCH_X86_64)
    // f16 is accepted only for fp8 weights, see isSupportedCompressedOperation()
    return {Type_t::f32, Type_t::bf16, Type_t::f16};
#elif defined(OV_CPU_WITH_KLEIDIAI)
    return {Type_t::f32};
#else
    return {};
#endif
}

bool FullyConnected::isSupportedOperation(const std::shared_ptr<const ov::Node>& op,
                                          std::string& errorMessage) noexcept {
    try {
        if (!ov::is_type<const ov::op::internal::FullyConnected>(op)) {
            return false;
        }

        if (ov::is_type<const ov::op::internal::FullyConnected>(op)) {
            if (!ov::op::util::is_on_path<ov::op::v0::Constant>(op->input_value(BIAS))) {
                errorMessage = "Only Constant operation on 'bias' input is supported";
                return false;
            }
        }

        if (ov::is_type<const ov::op::internal::FullyConnectedCompressed>(op)) {
            if (!ov::op::util::is_on_path<ov::op::v0::Constant>(op->input_value(WEIGHT_SCALES)) ||
                !ov::op::util::is_on_path<ov::op::v0::Constant>(op->input_value(WEIGHT_ZERO_POINTS))) {
                errorMessage =
                    "Only Constant operation on 'weight scales', and 'weight zero points' inputs is supported";
                return false;
            }
        }
    } catch (...) {
        return false;
    }

    return true;
}

// @todo replace 'inferencePrecision' check with 'fc->get_input_element_type(0) == ov::element::bf16'
// after bf16 pipeline is moved to ConvertPrecision
bool FullyConnected::isSupportedCompressedOperation([[maybe_unused]] const std::shared_ptr<ov::Node>& op,
                                                    [[maybe_unused]] size_t IC,
                                                    [[maybe_unused]] size_t OC,
                                                    [[maybe_unused]] size_t group_size,
                                                    [[maybe_unused]] const Config& config) noexcept {
#if defined(OPENVINO_ARCH_X86_64)
    try {
        std::string errorMessage;
        if (!isSupportedOperation(op, errorMessage)) {
            return false;
        }

        if (!ov::with_cpu_x86_avx2()) {
            return false;
        }

        const auto weightsPrecision = op->get_input_element_type(WEIGHTS);
        if (any_of(weightsPrecision, ov::element::f8e4m3, ov::element::f8e5m2)) {
            // No f32 x fp8 kernel, so the constant is folded unless the activations end up bf16/f16.
            // f32 counts as bf16 under the bf16 hint (enforced later) unless the node is excluded from it.
            auto activationPrecision = op->get_input_element_type(DATA);
            if (activationPrecision == ov::element::f32 && config.inferencePrecision == ov::element::bf16 &&
                !ov::is_conversion_disabled(op, ov::element::f16) &&
                !ov::is_conversion_disabled(op, ov::element::f32, ov::element::bf16)) {
                activationPrecision = ov::element::bf16;
            }
            if (!hasFp8WeightsDecompressionSupport(activationPrecision)) {
                return false;
            }
            // Grouped scales over IC are rejected by oneDNN for fp8 weights
            // (brgemm_matmul_utils.cpp, per-K weight scales check).
            if (group_size != IC) {
                return false;
            }
            // The fp8 dequantization scheme is scale-only.
            if (op->get_input_size() > WEIGHT_ZERO_POINTS &&
                op->get_input_element_type(WEIGHT_ZERO_POINTS) != ov::element::dynamic) {
                return false;
            }
            // oneDNN brgemm_matmul has no blocked B layouts for ndims > 3, which fp8 weights require.
            if (op->get_input_partial_shape(DATA).rank().get_length() > 3) {
                return false;
            }
            // Weights must be a real 2D [OC, IC] constant, not broadcast by the scale multiply.
            const auto& weightsShape = op->get_input_shape(WEIGHTS);
            if (weightsShape.size() != 2 || weightsShape[0] != OC || weightsShape[1] != IC) {
                return false;
            }
            // Same shape limits as the other weights decompression paths.
            return IC >= 4 && OC != 1;
        }

        bool useMatmulPrim = false;
        CPU_DEBUG_CAP_ENABLE(useMatmulPrim = getEnvBool("OV_CPU_ENABLE_DNNL_MAMTUL_FOR_FC");)
        // At the moment there is no implementation supporting integer weights decompression with f16 input
        // (subject to change once we completely switch to dnnl::matmul).
        if (!useMatmulPrim && op->get_input_element_type(DATA) == ov::element::f16) {
            return false;
        }

        if (ov::with_cpu_x86_avx512_core_amx() && config.inferencePrecision == ov::element::bf16) {
            // OneDNN AMX IP implementation has limited shapes support due to performance considerations. As a
            // current solution conditions below are copied from OneDNN to make sure correct IP impl will be
            // used since fallback one doesn't support weights decompression feature.
            size_t simdWidth = 16;
            size_t vnniFactor = 2;
            size_t maxSize = 512;
            auto amxRow = vnniFactor * simdWidth;

            if ((IC <= amxRow && OC <= amxRow) || (IC <= maxSize && OC <= maxSize && IC % amxRow != 0)) {
                return false;
            }
        }

        if (IC % group_size != 0 || group_size < 4 || OC == 1) {
            return false;
        }

        // 3D weights decompression is not supported due to the oneDNN limitations.
        if (op->get_input_partial_shape(WEIGHTS).rank().get_length() == 3) {
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
#elif defined(OV_CPU_WITH_KLEIDIAI)
    try {
        std::string errorMessage;
        if (!isSupportedOperation(op, errorMessage)) {
            return false;
        }
        if (!hasArmISASupport(ArmISA::DOTPROD)) {
            return false;
        }
        if (config.fcDynamicQuantizationGroupSize != UINT64_MAX) {
            return false;
        }

        const auto scalesShape = op->input(WEIGHT_SCALES).get_shape();
        const bool isChannelWise = shape_size(scalesShape) == OC;
        const bool hasValidGroupGeometry = IC % group_size == 0 && group_size >= 4 && OC != 1 && group_size % 32 == 0;
        const bool isGroupWise = !isChannelWise && hasValidGroupGeometry;

        if (!isChannelWise && !isGroupWise) {
            return false;
        }

        const auto weightsType = op->input(WEIGHTS).get_element_type();
        const bool hasWeightZeroPoints = op->get_input_size() > WEIGHT_ZERO_POINTS &&
                                         op->input(WEIGHT_ZERO_POINTS).get_element_type() != ov::element::dynamic;

        if (weightsType == ov::element::u4 && !hasWeightZeroPoints) {
            return false;
        }

        if (hasWeightZeroPoints) {
            const auto zeroPointsType = op->input(WEIGHT_ZERO_POINTS).get_element_type();
            // KleidiAI supports asymmetric INT4 only for group-wise u4.
            if (weightsType != ov::element::u4 || zeroPointsType != ov::element::u4 || !isGroupWise) {
                return false;
            }

            const auto zeroPointsShape = op->input(WEIGHT_ZERO_POINTS).get_shape();

            if (zeroPointsShape != scalesShape) {
                return false;
            }
        }
    } catch (...) {
        return false;
    }
    return true;
#else
    bool useMatmulPrim = false;
    CPU_DEBUG_CAP_ENABLE(useMatmulPrim = getEnvBool("OV_CPU_ENABLE_DNNL_MAMTUL_FOR_FC");)
    return useMatmulPrim;
#endif
}

void FullyConnected::initTensorParallelConfig(const GraphContext::CPtr& context) {
    if (context->getCPUStreamExecutor()) {
        if (!context->getCPUStreamExecutor()->get_rank().empty()) {
            // init tp_cfg.w_rank and tp_cfg.w_size
            tp_cfg.w_rank = context->getCPUStreamExecutor()->get_rank()[0];
            tp_cfg.w_size = ov::threading::message_manager()->get_num_sub_streams();
            tp_cfg.enable_tensor_parallel = tp_cfg.w_size > 1;
            tp_cfg.sub_memory = context->getSubMemory();
        }
    }
}

FullyConnected::FullyConnected(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, FCShapeInferFactory(op)) {
    std::string errorMessage;
    initTensorParallelConfig(context);
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    m_atoi[ARG_SRC] = DATA;
    m_atoi[ARG_WEI] = WEIGHTS;
    m_atoi[ARG_BIAS] = BIAS;

    auto mapArgToInput = [&op](std::unordered_map<size_t, size_t>& argToInput, size_t argId, size_t inputId) {
        if (op->get_input_size() > inputId && op->input(inputId).get_element_type() != ov::element::dynamic &&
            op->input(inputId).get_element_type() != ov::element::dynamic) {
            argToInput[argId] = inputId;
        }
    };

    if (ov::is_type<const ov::op::internal::FullyConnectedCompressed>(op)) {
        mapArgToInput(m_atoi, ARG_WEI | ARG_ATTR_SCALES, WEIGHT_SCALES);
        mapArgToInput(m_atoi, ARG_WEI | ARG_ATTR_ZERO_POINTS, WEIGHT_ZERO_POINTS);
        algorithm = Algorithm::FullyConnectedCompressed;
    } else if (ov::is_type<const ov::op::internal::FullyConnectedQuantizedLegacy>(op)) {
        mapArgToInput(m_atoi, ARG_DST_DEQ_SCALE, 3);
        algorithm = Algorithm::FullyConnectedQuantizedLegacy;
    } else if (ov::is_type<const ov::op::internal::FullyConnectedQuantized>(op)) {
        algorithm = Algorithm::FullyConnectedQuantized;
        OPENVINO_THROW_NOT_IMPLEMENTED("FullyConnectedQuantized is not implemented yet");
    } else {
        algorithm = Algorithm::FullyConnectedCommon;
    }
}

bool FullyConnected::canBeExecutedInInt8() const {
    auto srcType = getOriginalInputPrecisionAtPort(0);
    auto weiType = getOriginalInputPrecisionAtPort(1);

    return any_of(srcType, ov::element::u8, ov::element::i8) && weiType == ov::element::i8;
}

void FullyConnected::needPrepareParamsForTensorParallel() {
    if (tp_cfg.enable_tensor_parallel) {
        // must call in dynamic
        const auto dstMemoryBuffer = getDstMemoryAtPort(0);

        auto split_parts = [](int len, int n) {
            int average = len / n;
            std::vector<int> parts(n, average);
            parts.back() = len - average * (n - 1);
            return parts;
        };

        int dim = -1;
        const auto& dst_shape = dstMemoryBuffer->getShape();
        auto dst_desc = dstMemoryBuffer->getDescPtr();
        auto dims = dst_shape.getDims();
        if (dim < 0) {
            dim += static_cast<int>(dims.size());
        }
        CPU_NODE_ASSERT(static_cast<int>(dims[dim]) >= tp_cfg.w_size,
                        getName() + " dim[" + std::to_string(dim) + "] is " + std::to_string(dims[dim]) +
                            ", which is larger than w_size " + std::to_string(tp_cfg.w_size));
        auto splited_dim_vec = split_parts(static_cast<int>(dims[dim]), tp_cfg.w_size);

        VectorDims new_dims = std::move(dims);
        new_dims[dim] = splited_dim_vec[tp_cfg.w_rank];
        auto memory_desc = dst_desc->cloneWithNewDims(new_dims, true);
        tp_cfg.cached_dst->redefineDesc(std::move(memory_desc));
        memory[ARG_DST] = tp_cfg.cached_dst;
    }
}

void FullyConnected::prepareParams() {
    needPrepareParamsForTensorParallel();

    executor->update(memory);
    // @todo avoid updating implementation type in scope of every prepareParams call.
    // Currently the tests are implemented in such way that the actual used implementation type is changed
    // based on a shape and the expected implementation type is determined by the last shape.
    // I.e. for convolution it is different. The dymmy shape determines the expected implementation type.
    getSelectedPrimitiveDescriptor()->setImplementationType(executor->implType());
}

void FullyConnected::initTensorParallelSync() {
    if (tp_cfg.enable_tensor_parallel) {
        tp_cfg.id = tp_cfg.sub_memory->get_memory_id(tp_cfg.w_rank);
        CPU_NODE_ASSERT(tp_cfg.id >= 0, "Tensor Parallel Config ID cannot be negative.");
        tp_cfg.sub_memory->set_memory_used(tp_cfg.id, tp_cfg.w_rank);
        while (true) {
            std::lock_guard<std::mutex> lock(tp_cfg.sub_memory->_flagMutex);
            if (tp_cfg.sub_memory->_use_count[tp_cfg.id] == tp_cfg.w_size) {
                tp_cfg.sub_memory->_use_count[tp_cfg.id] = 0;
                for (int i = 0; i < tp_cfg.w_size; i++) {
                    tp_cfg.sub_memory->_memorys_table[tp_cfg.id][i].flag = false;
                }
            }
            if (tp_cfg.sub_memory->_use_count[tp_cfg.id] == 0) {
                break;
            }
        }
    }
}

void FullyConnected::execTensorParallelSync() {
    if (tp_cfg.enable_tensor_parallel) {
        const auto& cpu_parallel = context->getCpuParallel();
        // dst
        auto dst = getDstMemoryAtPort(0);
        auto* dst_ptr = static_cast<uint8_t*>(dst->getData());

        const auto& shape = dst->getShape();
        auto dims = shape.getDims();
        auto prec = dst->getPrecision();

        // cur dst
        auto cur_dst = memory[ARG_DST];

        auto split_parts = [](int len, int n) {
            int average = len / n;
            std::vector<int> parts(n, average);
            parts.back() = len - average * (n - 1);
            return parts;
        };

        const auto dim = static_cast<int>(dims.size() - 1);
        // selected dim bytes
        auto channel_size = dims[dim] * prec.size();
        // total bytes
        auto mem_size = dst->getSize();
        // the steps need to copy.
        const size_t count = (mem_size / channel_size);

        auto splited_dim_vec = split_parts(static_cast<int>(dims[dim]), tp_cfg.w_size);
        const auto strideSize = splited_dim_vec[0] * prec.size();

        tp_cfg.sub_memory->_memorys_table[tp_cfg.id][tp_cfg.w_rank].send_buf = cur_dst->getData();
        tp_cfg.sub_memory->_memorys_table[tp_cfg.id][tp_cfg.w_rank].flag = true;

        std::vector<int> wait_list(tp_cfg.w_size, 1);
        while (true) {
            int wait_size = 0;
            for (int idx = 0; idx < tp_cfg.w_size; idx++) {
                if (wait_list[idx] > 0 && tp_cfg.sub_memory->_memorys_table[tp_cfg.id][idx].flag) {
                    auto* new_ptr = static_cast<uint8_t*>(tp_cfg.sub_memory->_memorys_table[tp_cfg.id][idx].send_buf);
                    const auto copySize = splited_dim_vec[idx] * prec.size();  // bytes of half selected dim.
                    const size_t unloop = 8;
                    size_t step = count / unloop;
                    cpu_parallel->parallel_for(step, [&](size_t i) {
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop) * channel_size,
                                   new_ptr + (i * unloop) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 1) * channel_size,
                                   new_ptr + (i * unloop + 1) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 2) * channel_size,
                                   new_ptr + (i * unloop + 2) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 3) * channel_size,
                                   new_ptr + (i * unloop + 3) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 4) * channel_size,
                                   new_ptr + (i * unloop + 4) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 5) * channel_size,
                                   new_ptr + (i * unloop + 5) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 6) * channel_size,
                                   new_ptr + (i * unloop + 6) * copySize,
                                   copySize);
                        cpu_memcpy(dst_ptr + idx * strideSize + (i * unloop + 7) * channel_size,
                                   new_ptr + (i * unloop + 7) * copySize,
                                   copySize);
                    });
                    size_t tail = count & ~(unloop - 1);
                    for (size_t i = tail; i < count; ++i) {
                        size_t dst_offset = i * channel_size + idx * strideSize;
                        size_t src_offset = i * copySize;
                        cpu_parallel_memcpy(dst_ptr + dst_offset, new_ptr + src_offset, copySize);
                    }
                    wait_list[idx] = 0;
                }
                wait_size += wait_list[idx];
            }
            if (wait_size == 0) {
                break;
            }
        }
        {
            std::lock_guard<std::mutex> lock(tp_cfg.sub_memory->_flagMutex);
            tp_cfg.sub_memory->_use_count[tp_cfg.id]++;
        }
    }
}

void FullyConnected::execute([[maybe_unused]] const dnnl::stream& strm) {
    initTensorParallelSync();

    executor->execute(memory);

    execTensorParallelSync();
}

void FullyConnected::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool FullyConnected::canFuse(const NodePtr& node) const {
#if defined(OV_CPU_WITH_KLEIDIAI)
    // Compressed weights are executed only by the KleidiAI executor, which supports a single fused activation
    // that keeps the output type. Fusing anything else would leave no executor that can run the node.
    if (getAlgorithm() == Algorithm::FullyConnectedCompressed &&
        (!fusedWith.empty() || node->getType() != Type::Eltwise ||
         !MatMulKleidiAIExecutor::isSupportedActivation(node->getAlgorithm()) ||
         node->getOriginalOutputPrecisionAtPort(0) != getOriginalOutputPrecisionAtPort(0))) {
        return false;
    }
#endif
    if (node->getType() == Type::FakeQuantize) {
        auto* fq = dynamic_cast<FakeQuantize*>(node.get());
        if (!fq) {
            DEBUG_LOG("Invalid dynamic_cast FakeQuantize pointer");
            return false;
        }
#if defined(OV_CPU_WITH_ACL)
        // ACL int8 FullyConnected (u8/i8 activations) takes a FakeQuantize with per-tensor input scale/shift and
        // applies it only through the destination scale and zero point, so such a FakeQuantize is fused only if its
        // output scale/shift folds into them (see ACLLowpFullyConnectedExecutor). Other FakeQuantize post-ops
        // (floating-point FullyConnected, per-channel input ranges) are applied by oneDNN.
        if (any_of(getOriginalInputPrecisionAtPort(DATA), ov::element::u8, ov::element::i8) &&
            fq->getInputScale().size() == 1 && fq->getInputShift().size() <= 1 &&
            !canFoldFakeQuantizeOutputShift(fq->getOutputScale(), fq->getOutputShift())) {
            return false;
        }
#endif
        if (fq->getBroadcastingPolicy() != FakeQuantize::BroadcastingPolicy::PerTensor) {
            const auto& dstShape = getOutputShapeAtPort(0);
            auto dataRanks = dstShape.getRank();
            // only per-OC or per-Tensor fakequantize can be postOps
            if (fq->getAxis() != dataRanks - 1) {
                DEBUG_LOG("reject FakeQuantize ",
                          fq->getName(),
                          "(axis=",
                          fq->getAxis(),
                          ") from fusing into ",
                          getName(),
                          " with dst shape ",
                          dstShape);
                return false;
            }
        }
    }
    return canFuseSimpleOperation(node);
}

bool FullyConnected::created() const {
    return getType() == Type::FullyConnected;
}

void FullyConnected::toNumaNodeImpl(int numaID) {
    executor->moveMemToNumaNode(numaID);
}

const std::vector<impl_desc_type>& FullyConnected::getDefaultImplPriority() {
    static const std::vector<impl_desc_type> priorities = {
        impl_desc_type::unknown,
        impl_desc_type::acl,
        impl_desc_type::brgemm_sparse_avx512_amx,
        impl_desc_type::brgemm_avx512_amx,
        impl_desc_type::brgconv_avx512_1x1,
        impl_desc_type::brgemm_avx512,
        impl_desc_type::brgemm_avx2,
        impl_desc_type::gemm_blas,
        impl_desc_type::gemm_avx512,
        impl_desc_type::gemm_avx2,
        impl_desc_type::gemm_any,
        impl_desc_type::gemm,
        impl_desc_type::jit_gemm,
        impl_desc_type::jit_uni_dw,
        impl_desc_type::jit_uni_1x1,
        impl_desc_type::jit_uni,
        impl_desc_type::jit_avx512_dw,
        impl_desc_type::jit_avx512_1x1,
        impl_desc_type::jit_avx512,
        impl_desc_type::jit_avx2_dw,
        impl_desc_type::jit_avx2_1x1,
        impl_desc_type::jit_avx2,
        impl_desc_type::ref,
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
        impl_desc_type::ref_any,
#endif
    };

    return priorities;
}

// @todo Should be moved to the transformations / optimization stages?
static bool useSparseWeightsDecompression(const NodePtr& weightsInput,
                                          const ov::element::Type inputType,
                                          const float sparseWeiDecompressionRate) {
    const auto minSparseRate = sparseWeiDecompressionRate;

    if (minSparseRate == 1.F) {
        return false;
    }

    if (!ov::with_cpu_x86_avx512_core_amx()) {
        return false;
    }

    const auto constNode = std::dynamic_pointer_cast<Input>(weightsInput);
    if (!constNode) {
        return false;
    }

    const auto weiMemory = constNode->getMemoryPtr();
    OPENVINO_ASSERT(weiMemory, "Cannot get const blob");

    const auto weiDims = weiMemory->getShape().getStaticDims();
    if (weiDims.size() != 2 || weiDims[0] % 64 != 0 || weiDims[1] % 64 != 0) {
        return false;
    }

    const auto weightsType = weiMemory->getPrecision();
    if (none_of(inputType, u8, i8) || weightsType != i8) {
        return false;
    }

    const auto* const weightsData = weiMemory->getDataAs<const int8_t>();
    auto elementsCount = weiMemory->getDescWithType<BlockedMemoryDesc>()->getPaddedElementsCount();
    size_t zerosCount = 0;
    for (size_t i = 0; i < elementsCount; i++) {
        if (weightsData[i] == 0) {
            zerosCount++;
        }
    }

    DEBUG_LOG("elementsCount = ",
              elementsCount,
              ", zerosCount = ",
              zerosCount,
              ", nnzCount = ",
              elementsCount - zerosCount);

    auto sparseRate = (elementsCount > 0) ? (static_cast<float>(zerosCount) / static_cast<float>(elementsCount)) : 0.0F;

    DEBUG_LOG("Sparse rate = ",
              sparseRate * 100,
              "%, min sparse rate = ",
              minSparseRate * 100,
              "%, use sparse weights = ",
              sparseRate >= minSparseRate);

    return sparseRate >= minSparseRate;
}

void FullyConnected::initSupportedPrimitiveDescriptors() {
    attrs.sparseWeights = useSparseWeightsDecompression(getParentEdgeAt(WEIGHTS)->getParent(),
                                                        getOriginalInputPrecisionAtPort(DATA),
                                                        context->getConfig().fcSparseWeiDecompressionRate);
    attrs.dynamicQuantizationGroupSize = context->getConfig().fcDynamicQuantizationGroupSize;
    attrs.modelType = context->getConfig().modelType;

    attrs.dqScales = getDQScales();
    attrs.postOps = getPostOps(fusedWith);

    const auto& srcTypes = getOriginalInputPrecisions();
    auto dstTypes = getOriginalOutputPrecisions();
    // @todo graph optimizer should update original output precisions instead
    if (!fusedWith.empty()) {
        dstTypes = fusedWith.back()->getOriginalOutputPrecisions();
    }

    VecMemoryDescs srcDescs;
    const auto& creatorsMap = BlockedDescCreator::getCommonCreators();
    for (size_t i = 0; i < srcTypes.size(); i++) {
        if (srcTypes[i] == element::dynamic) {
            srcDescs.push_back(MemoryDescUtils::makeEmptyDesc());
            continue;
        }
        const auto srcDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(srcTypes[i], getInputShapeAtPort(i));
        srcDescs.push_back(srcDesc);
    }

    VecMemoryDescs dstDescs;
    for (size_t i = 0; i < dstTypes.size(); i++) {
        const auto dstDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(dstTypes[i], getOutputShapeAtPort(i));
        dstDescs.push_back(dstDesc);
    }

    MemoryDescArgs descs{
        {ARG_SRC, srcDescs[DATA]},
        {ARG_WEI, srcDescs[WEIGHTS]},
        {ARG_BIAS, srcDescs[BIAS]},
        {ARG_DST, dstDescs[0]},
    };

    auto executionContext = std::make_shared<ExecutorContext>(context, getImplPriority(), privateWeightCache);
    factory = std::make_shared<ExecutorFactory<FCAttrs>>(attrs, executionContext, descs);
    const std::vector<MemoryDescArgs> nodeDescriptorsList = factory->getProperMemoryDescriptors(descs);
    const MemoryDescArgs& nodeDescriptors = nodeDescriptorsList.front();

    NodeConfig nodeConfig;
    nodeConfig.inConfs.resize(srcDescs.size());
    for (const auto& desc : nodeDescriptors) {
        if (auto it = m_atoi.find(desc.first); it != m_atoi.end()) {
            nodeConfig.inConfs[it->second] = PortConfig(desc.second);
        }
    }

    // add extra inputs bypassing proper memory descriptors
    // @todo pass all the input descriptors to getProperMemoryDescriptors and allow
    // to ignore extra input descriptors if necessery
    for (size_t i = 3; i < srcDescs.size(); i++) {
        nodeConfig.inConfs[i] = PortConfig(srcDescs[i]);
    }

    const int inPlace = canBeInPlace() ? 0 : -1;
    nodeConfig.outConfs.emplace_back(nodeDescriptors.at(ARG_DST), BlockedMemoryDesc::FULL_MASK, inPlace);

    supportedPrimitiveDescriptors.emplace_back(nodeConfig, impl_desc_type::undef);
}

void FullyConnected::needSplitMemoryForTensorParallel() {
    if (tp_cfg.enable_tensor_parallel) {
        auto src = getSrcMemoryAtPort(DATA);
        auto wgt = getSrcMemoryAtPort(WEIGHTS);
        auto dst = getDstMemoryAtPort(0);
        // src
        memory[ARG_SRC] = getSrcMemoryAtPort(DATA);
        // wgt
        // split N direction
        tp_cfg.cached_splited_weight =
            attrs.weightsNonTransposed
                ? split_vertical(context->getEngine(), wgt, 0, tp_cfg.w_rank, tp_cfg.w_size, context->getCpuParallel())
                : split_horizontal(context->getEngine(), wgt, 0, tp_cfg.w_rank, tp_cfg.w_size);
        memory[ARG_WEI] = tp_cfg.cached_splited_weight;
        // bias
        const auto& bias = getSrcMemoryAtPort(BIAS);
        if (!bias->getDesc().empty()) {
            auto select_bias = split_horizontal(context->getEngine(), bias, 0, tp_cfg.w_rank, tp_cfg.w_size);
            tp_cfg.cached_splited_bias = std::move(select_bias);
        } else {
            tp_cfg.cached_splited_bias = MemoryDescUtils::makeEmptyMemory(context);
        }
        memory[ARG_BIAS] = tp_cfg.cached_splited_bias;
        // dst
        memory[ARG_DST] = getDstMemoryAtPort(0);
        tp_cfg.cached_dst = split_horizontal(context->getEngine(), dst, -1, tp_cfg.w_rank, tp_cfg.w_size, false);

        if (auto it = memory.find(ARG_DST | ARG_ATTR_SCALES); it != memory.end()) {
            it->second = split_horizontal(context->getEngine(), it->second, 0, tp_cfg.w_rank, tp_cfg.w_size);
        }

        if (auto it = memory.find(ARG_WEI | ARG_ATTR_SCALES); it != memory.end()) {
            auto scale_mem = std::const_pointer_cast<IMemory>(it->second);
            it->second = attrs.weightsNonTransposed
                             ? split_vertical(context->getEngine(),
                                              scale_mem,
                                              0,
                                              tp_cfg.w_rank,
                                              tp_cfg.w_size,
                                              context->getCpuParallel())
                             : split_horizontal(context->getEngine(), scale_mem, 0, tp_cfg.w_rank, tp_cfg.w_size);
        }

        if (auto it = memory.find(ARG_WEI | ARG_ATTR_ZERO_POINTS); it != memory.end()) {
            auto zeropoint_mem = std::const_pointer_cast<IMemory>(it->second);
            auto element_num = zeropoint_mem->getSize() / zeropoint_mem->getPrecision().size();
            if (element_num != 1) {
                it->second =
                    attrs.weightsNonTransposed
                        ? split_vertical(context->getEngine(),
                                         zeropoint_mem,
                                         0,
                                         tp_cfg.w_rank,
                                         tp_cfg.w_size,
                                         context->getCpuParallel())
                        : split_horizontal(context->getEngine(), zeropoint_mem, 0, tp_cfg.w_rank, tp_cfg.w_size);
            }
        }
    }
}

void FullyConnected::needUpdateTensorParalelConfig() {
    // tensor parallel should be disabled in two conditions.
    // 1. weight shape is dynamic
    // 2. last dim can be splited.
    if (tp_cfg.enable_tensor_parallel) {
        const auto& shape = getSrcMemoryAtPort(WEIGHTS)->getShape();
        if (shape.isDynamic() || shape.getDims()[0] < static_cast<size_t>(tp_cfg.w_size)) {
            tp_cfg.enable_tensor_parallel = false;
            return;
        }
        const bool is3DwithMultipleInputChannels = shape.getRank() == 3 && shape.getDims().back() > 1;
        if (is3DwithMultipleInputChannels) {
            tp_cfg.enable_tensor_parallel = false;
            return;
        }
    }
}

void FullyConnected::createPrimitive() {
    needUpdateTensorParalelConfig();

    for (const auto& entry : m_atoi) {
        const auto argumentId = entry.first;
        const auto inputId = entry.second;
        memory[static_cast<int>(argumentId)] = getSrcMemoryAtPort(inputId);
    }

    memory[ARG_DST] = getDstMemoryAtPort(0);

    needSplitMemoryForTensorParallel();
    // @todo should we preconfigure only for dynamic shapes?
    // Since for static shapes primitive is created in scope of compile_model() anyway
    executor = factory->make(memory);

    Node::createPrimitive();
}

#if defined(OV_CPU_WITH_ACL)
namespace {
// Keeps only the descriptor of a freed buffer. If the data is still requested, it is computed again.
class ReleasedMemory : public Memory {
public:
    ReleasedMemory(const dnnl::engine& engine, const MemoryDescPtr& desc, std::function<MemoryPtr()> restore = {})
        : Memory(engine, desc, noData(desc->getCurrentMemSize())),
          m_restore(std::move(restore)) {}

    // No lock is needed: the graph lock serialises the requests of one stream, and the streams don't share what they
    // write here.
    void* getData() const override {
        if (!m_restored && m_restore) {
            m_restored = m_restore();
        }
        return m_restored ? m_restored->getData() : Memory::getData();
    }

private:
    static MemoryBlockPtr noData(size_t size) {
        auto block = std::make_shared<DnnlMemoryBlock>(std::make_unique<MemoryBlockWithReuse>());
        block->setExtBuff(nullptr, size);
        return block;
    }

    std::function<MemoryPtr()> m_restore;
    mutable MemoryPtr m_restored;
};
}  // namespace

void FullyConnected::releaseDecompressedWeights() {
    if (tp_cfg.enable_tensor_parallel || !executor->ownsWeights()) {
        return;
    }
    // In f32 KleidiAI takes over from ACL and looks packed weights up by data address, so a freed and reused address
    // could give it another layer's pack.
    if (memory.at(ARG_WEI)->getPrecision() == ov::element::f32) {
        return;
    }

    // The constant nodes that have computed the weights, in the execution order
    std::vector<NodePtr> producers;
    for (auto node = getParentEdgeAt(WEIGHTS)->getParent();
         node->isConstant() && any_of(node->getType(), Type::Convert, Type::Eltwise, Type::Reshape) &&
         node->getChildEdges().size() == 1;
         node = node->getParentEdgeAt(0)->getParent()) {
        producers.insert(producers.begin(), node);
    }
    if (producers.empty()) {
        return;
    }

    // ACL rejects tensors with more than 2^31 - 17 elements. The next executor (oneDNN) is created at that
    // moment and reads the original weights, so decompress them again from the model constant.
    auto restore = [producers, engine = getEngine()] {
        std::vector<MemoryPtr> released;
        released.reserve(producers.size());
        for (const auto& node : producers) {
            released.push_back(node->getChildEdgeAt(0)->getMemoryPtr());
        }
        // The nodes can write only to their edges, so the new buffers are there just for the time of the execution
        auto resetEdges = [&] {
            for (size_t i = 0; i < producers.size(); i++) {
                producers[i]->getChildEdgeAt(0)->replaceMemory(released[i]);
                producers[i]->cleanup();
            }
        };
        try {
            for (size_t i = 0; i < producers.size(); i++) {
                const auto& node = producers[i];
                const auto edge = node->getChildEdgeAt(0);
                const auto desc = released[i]->getDescPtr();
                if (node->isExecutable()) {
                    edge->replaceMemory(std::make_shared<Memory>(engine, desc));
                    node->invalidateDynamicPreparationCache();
                    node->createPrimitive();
                    node->executeStatic({});
                } else {  // in-place Reshape
                    auto block = node->getParentEdgeAt(0)->getMemoryPtr()->getMemoryBlock();
                    edge->replaceMemory(std::make_shared<Memory>(engine, desc, block));
                }
            }
        } catch (...) {
            resetEdges();
            throw;
        }
        auto weights = producers.back()->getChildEdgeAt(0)->getMemoryPtr();
        resetEdges();
        return weights;
    };

    for (const auto& node : producers) {
        const auto edge = node->getChildEdgeAt(0);
        edge->replaceMemory(std::make_shared<ReleasedMemory>(getEngine(), edge->getMemoryPtr()->getDescPtr()));
        node->cleanup();
    }
    memory[ARG_WEI] = std::make_shared<ReleasedMemory>(getEngine(), memory.at(ARG_WEI)->getDescPtr(), restore);
    getParentEdgeAt(WEIGHTS)->replaceMemory(memory[ARG_WEI]);
}
#endif

ov::element::Type FullyConnected::getRuntimePrecision() const {
    std::vector<ov::element::Type> srcTypes;
    // Don't take bias precision into account
    const size_t inputsNumLimit = 2;
    const auto inputSize = std::min(getParentEdges().size(), inputsNumLimit);

    for (size_t i = 0; i < inputSize; i++) {
        auto parentEdge = getParentEdgeAt(i);
        if (parentEdge && parentEdge->getStatus() == Edge::Status::Validated) {
            srcTypes.emplace_back(parentEdge->getMemoryPtr()->getPrecision());
        }
    }

    return getMaxPrecision(srcTypes);
}

}  // namespace ov::intel_cpu::node
