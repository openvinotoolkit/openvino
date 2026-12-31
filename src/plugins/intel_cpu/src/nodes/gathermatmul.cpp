// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gathermatmul.h"

#include <cstddef>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <unordered_map>

#include "common/blocked_desc_creator.h"
#include "config.h"
#include "cpu_types.h"
#if defined(OPENVINO_ARCH_X86_64)
#    include "utils/precision_support.h"
#endif
#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include "cpu/x64/cpu_isa_traits.hpp"
#endif
#if defined(OPENVINO_ARCH_ARM64)
#    include <cstdint>
#    include <limits>

#    include "openvino/core/shape.hpp"
#    include "utils/arm_isa_support.h"
#endif
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "node.h"
#include "node_config.h"
#ifdef OPENVINO_ARCH_X86_64
#    include "nodes/executors/dnnl/dnnl_inner_product_gemm.hpp"
#endif
#include "nodes/executors/executor.hpp"
#include "nodes/executors/executor_factory.hpp"
#include "nodes/executors/gathermatmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "ov_ops/gather_matmul.hpp"
#include "ov_ops/gather_matmul_compressed.hpp"
#include "shape_inference/custom/gathermatmul.hpp"
#include "transformations/utils/utils.hpp"

namespace ov::intel_cpu::node {

bool GatherMatmul::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        const bool isGatherMatmul = ov::is_type<ov::op::internal::GatherMatmul>(op);
        const bool isGatherMatmulCompressed = ov::is_type<ov::op::internal::GatherMatmulCompressed>(op);

        if (!isGatherMatmul && !isGatherMatmulCompressed) {
            errorMessage = "Only GatherMatmul and GatherMatmulCompressed operations are supported. Got: " +
                           std::string(op->get_type_info().name);
            return false;
        }

        if (!ov::op::util::is_on_path<ov::op::v0::Constant>(op->input_value(WEIGHTS))) {
            errorMessage = "Only constant weights are supported for GatherMatmul operation";
            return false;
        }

        if (isGatherMatmulCompressed) {
            if (op->get_input_size() > WEIGHT_SCALES) {
                if (!ov::op::util::is_on_path<ov::op::v0::Constant>(op->input_value(WEIGHT_SCALES))) {
                    errorMessage = "Only constant weight scales are supported for GatherMatmul operation";
                    return false;
                }
            }
            if (op->get_input_size() > WEIGHT_ZERO_POINTS) {
                if (!ov::op::util::is_on_path<ov::op::v0::Constant>(op->input_value(WEIGHT_ZERO_POINTS))) {
                    errorMessage = "Only constant weight zero points are supported for GatherMatmul operation";
                    return false;
                }
            }
        }

        if (op->get_input_size() > BIAS) {
            const auto& biasInput = op->input_value(BIAS);
            if (biasInput.get_element_type() != ov::element::dynamic) {
                if (!ov::op::util::is_on_path<ov::op::v0::Constant>(biasInput)) {
                    errorMessage = "Only constant bias is supported for GatherMatmul operation";
                    return false;
                }
            }
        }
    } catch (...) {
        return false;
    }
    return true;
}

bool GatherMatmul::isSupportedCompressedOperation([[maybe_unused]] const std::shared_ptr<ov::Node>& op,
                                                  [[maybe_unused]] size_t IC,
                                                  [[maybe_unused]] size_t OC,
                                                  [[maybe_unused]] size_t group_size,
                                                  [[maybe_unused]] const Config& config) noexcept {
#ifdef OPENVINO_ARCH_X86_64
    try {
        std::string errorMessage;
        if (!isSupportedOperation(op, errorMessage)) {
            return false;
        }

        if (!hasAvx2Support()) {
            return false;
        }

        if (dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx) &&
            config.inferencePrecision == ov::element::bf16) {
            // OneDNN AMX IP implementation has limited shapes support due to performance considerations. As a
            // current solution conditions below are copied from OneDNN to make sure correct IP impl will be
            // used since fallback one doesn't support weights decompression feature.
            constexpr size_t simdWidth = 16;
            constexpr size_t vnniFactor = 2;
            constexpr size_t maxSize = 512;
            constexpr size_t amxRow = vnniFactor * simdWidth;

            if ((IC <= amxRow && OC <= amxRow) || (IC <= maxSize && OC <= maxSize && IC % amxRow != 0)) {
                return false;
            }
        }

        if (IC % group_size != 0) {
            return false;  // sanity check IC must be evenly divided by the group size
        }

        if (group_size < 4) {
            return false;  // minimal group size should be 4
        }

        if (OC == 1) {
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
#elif defined(OPENVINO_ARCH_ARM64)
    try {
        std::string errorMessage;
        if (!isSupportedOperation(op, errorMessage)) {
            return false;
        }
        if (!hasArmISASupport(ArmISA::DOTPROD) && !hasArmISASupport(ArmISA::I8MM)) {
            return false;
        }
        if (config.fcDynamicQuantizationGroupSize != std::numeric_limits<uint64_t>::max()) {
            return false;
        }
        // scales are mandatory, and the KleidiAI executor reads them as f32.
        if (op->get_input_size() <= WEIGHT_SCALES || op->input(WEIGHT_SCALES).get_element_type() != ov::element::f32) {
            return false;
        }
        const auto& weightsShape = op->input(WEIGHTS).get_shape();
        const auto& scalesShape = op->input(WEIGHT_SCALES).get_shape();
        // Mirror the executor: weights are [E, N, K] and scales must be [E, N, ...] to be split per expert.
        if (weightsShape.size() != 3 || scalesShape.size() < 2 || scalesShape[0] != weightsShape[0] ||
            scalesShape[1] != weightsShape[1]) {
            return false;
        }
        const size_t numGroups = shape_size(ov::Shape(scalesShape.begin() + 2, scalesShape.end()));
        const bool isChannelWise = numGroups == 1;
        // Same geometry the KleidiAI group kernels assert on (group size multiple of 32).
        const bool hasValidGroupGeometry = group_size != 0 && IC % group_size == 0 && OC != 1 && group_size % 32 == 0;
        // The executor treats scales as [N, numGroups] contiguous groups along K, so the groups must cover K exactly.
        const bool isGroupWise = !isChannelWise && numGroups * group_size == IC && hasValidGroupGeometry;
        if (!isChannelWise && !isGroupWise) {
            return false;
        }
        const auto weightsType = op->input(WEIGHTS).get_element_type();
        // KleidiAI packs 4-bit rows as whole bytes and experts are split at byte granularity, so K must be even.
        if (weightsType.bitwidth() == 4 && weightsShape[2] % 2 != 0) {
            return false;
        }
        // KleidiAI implements INT8 only with channel-wise scales.
        if (weightsType == ov::element::i8 && !isChannelWise) {
            return false;
        }
        const bool hasWeightZeroPoints = op->get_input_size() > WEIGHT_ZERO_POINTS &&
                                         op->input(WEIGHT_ZERO_POINTS).get_element_type() != ov::element::dynamic;
        // Symmetric weights must be i4/i8; u4 is only produced by asymmetric exports.
        if (weightsType == ov::element::u4 && !hasWeightZeroPoints) {
            return false;
        }
        if (hasWeightZeroPoints) {
            // KleidiAI supports asymmetric INT4 only as group-wise u4 weights with u4 zero-points
            // (mirrors FullyConnected::isSupportedCompressedOperation on ARM).
            const auto zeroPointsType = op->input(WEIGHT_ZERO_POINTS).get_element_type();
            if (weightsType != ov::element::u4 || zeroPointsType != ov::element::u4 || !isGroupWise) {
                return false;
            }
            if (op->input(WEIGHT_ZERO_POINTS).get_shape() != scalesShape) {
                return false;
            }
            // Zero-points are split per expert at byte granularity, so each expert's u4 slice must be
            // byte-aligned; otherwise experts after the first would read shifted nibbles.
            if (weightsShape[0] > 1 && (weightsShape[1] * numGroups) % 2 != 0) {
                return false;
            }
        }
    } catch (...) {
        return false;
    }
    return true;
#else
    return false;
#endif
}

ov::element::TypeVector GatherMatmul::getSupportedCompressedWeightsTypes() {
    using ov::element::Type_t;
#ifdef OPENVINO_ARCH_X86_64
    return utils::supported_compressed_weights_types();
#elif defined(OPENVINO_ARCH_ARM64)
    return {Type_t::i8, Type_t::i4, Type_t::u4};
#else
    return {};
#endif
}

ov::element::TypeVector GatherMatmul::getSupportedCompressedActivationsTypes() {
#ifdef OPENVINO_ARCH_X86_64
    return utils::supported_compressed_activations_types();
#else
    return {ov::element::f32};
#endif
}

GatherMatmul::GatherMatmul(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, GatherMatmulShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }

    algorithm = ov::is_type<ov::op::internal::GatherMatmulCompressed>(op) ? Algorithm::GatherMatmulCompressed
                                                                          : Algorithm::GatherMatmulDefault;

    m_atoi[ARG_SRC] = DATA;
    m_atoi[ARG_WEI] = WEIGHTS;
    m_atoi[ARG_SRC_1] = INDICES;
    m_atoi[ARG_BIAS] = BIAS;
    if (algorithm == Algorithm::GatherMatmulCompressed) {
        m_atoi[ARG_SRC_3] = WEIGHT_SCALES;
        m_atoi[ARG_SRC_4] = WEIGHT_ZERO_POINTS;
    }
}

void GatherMatmul::initSupportedPrimitiveDescriptors() {
    const auto& srcTypes = getOriginalInputPrecisions();
    auto dstTypes = getOriginalOutputPrecisions();
    if (!fusedWith.empty()) {
        dstTypes = fusedWith.back()->getOriginalOutputPrecisions();
    }

    const auto& creatorsMap = BlockedDescCreator::getCommonCreators();

    auto makeSrcDesc = [&](size_t port) -> MemoryDescPtr {
        if (port >= srcTypes.size() || srcTypes[port] == ov::element::dynamic) {
            return MemoryDescUtils::makeEmptyDesc();
        }
        return creatorsMap.at(LayoutType::ncsp)->createSharedDesc(srcTypes[port], getInputShapeAtPort(port));
    };

    MemoryDescArgs descs;
    descs[ARG_SRC] = makeSrcDesc(DATA);
    descs[ARG_WEI] = makeSrcDesc(WEIGHTS);
    descs[ARG_SRC_1] = makeSrcDesc(INDICES);
    descs[ARG_BIAS] = makeSrcDesc(BIAS);
    descs[ARG_SRC_3] =
        algorithm == Algorithm::GatherMatmulCompressed ? makeSrcDesc(WEIGHT_SCALES) : MemoryDescUtils::makeEmptyDesc();
    descs[ARG_SRC_4] = algorithm == Algorithm::GatherMatmulCompressed ? makeSrcDesc(WEIGHT_ZERO_POINTS)
                                                                      : MemoryDescUtils::makeEmptyDesc();
    descs[ARG_DST] = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(dstTypes.front(), getOutputShapeAtPort(0));

    m_attrs.dynamicQuantizationGroupSize = context->getConfig().fcDynamicQuantizationGroupSize;

    auto executionContext = std::make_shared<ExecutorContext>(context, getImplPriority(), privateWeightCache);
    m_factory = std::make_shared<ExecutorFactory<GatherMatmulAttrs>>(m_attrs, executionContext, descs);

    const auto nodeDescriptorsList = m_factory->getProperMemoryDescriptors(descs);
    for (const auto& nodeDescriptors : nodeDescriptorsList) {
        NodeConfig nodeConfig;
        nodeConfig.inConfs.resize(srcTypes.size());

        for (const auto& [argId, portId] : m_atoi) {
            if (nodeDescriptors.count(argId)) {
                nodeConfig.inConfs[portId] = PortConfig{nodeDescriptors.at(argId)};
            }
        }

        nodeConfig.outConfs.emplace_back(nodeDescriptors.at(ARG_DST));

        supportedPrimitiveDescriptors.emplace_back(nodeConfig, impl_desc_type::undef);
    }
}

void GatherMatmul::createPrimitive() {
    for (const auto& [argId, portId] : m_atoi) {
        m_memory[argId] = getSrcMemoryAtPort(portId);
    }

    if (algorithm != Algorithm::GatherMatmulCompressed) {
        m_memory[ARG_SRC_3] = MemoryDescUtils::makeEmptyMemory(context);
        m_memory[ARG_SRC_4] = MemoryDescUtils::makeEmptyMemory(context);
    }
    m_memory[ARG_DST] = getDstMemoryAtPort(0);

    m_executor = m_factory->make(m_memory);

    Node::createPrimitive();

    getSelectedPrimitiveDescriptor()->setImplementationType(m_executor->implType());
}

void GatherMatmul::prepareParams() {
    for (const auto& [argId, portId] : m_atoi) {
        m_memory[argId] = getSrcMemoryAtPort(portId);
    }
    m_memory[ARG_DST] = getDstMemoryAtPort(0);

    m_executor->update(m_memory);
    getSelectedPrimitiveDescriptor()->setImplementationType(m_executor->implType());
}

bool GatherMatmul::isExecutable() const {
    return !isInputTensorAtPortEmpty(0);  // only data shape matters
}

void GatherMatmul::execute(const dnnl::stream& /*strm*/) {
    m_executor->execute(m_memory);
}

void GatherMatmul::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool GatherMatmul::created() const {
    return getType() == Type::GatherMatmul;
}

}  // namespace ov::intel_cpu::node