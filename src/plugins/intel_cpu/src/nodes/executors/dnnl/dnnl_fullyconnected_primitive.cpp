// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_fullyconnected_primitive.hpp"

#include <oneapi/dnnl/dnnl_types.h>

#include <cassert>
#include <common/primitive_attr.hpp>
#include <common/primitive_hashing.hpp>
#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <utility>
#include <vector>

#include "config.h"
#include "cpu_memory.h"
#include "cpu_shape.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "dnnl_postops_composer.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/common/cpu_convert.h"
#include "nodes/executors/dnnl/dnnl_aliases.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "thread_pool_imp.hpp"
#include "utils/cpu_utils.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using namespace dnnl;
using namespace ov::element;
using namespace executor;

// @todo rewrite using hash_builder
size_t DnnlFCPrimitive::Key::hash() const {
    using namespace dnnl::impl;
    using namespace dnnl::impl::primitive_hashing;

    size_t seed = 0;

    for (const auto& ptr : {src, wei, bias, dst}) {
        if (ptr) {
            seed = hash_combine(seed, get_md_hash(*ptr->getDnnlDesc().get()));
        }
    }

    seed = hash_combine(seed, get_attr_hash(*attr.get()));
    seed = hash_combine(seed, sparseWeights);
    seed = hash_combine(seed, modelType);

    return seed;
}

bool DnnlFCPrimitive::Key::operator==(const Key& rhs) const {
    bool result = true;

    if (src != rhs.src) {
        result = result && src && rhs.src && src->getDnnlDesc() == rhs.src->getDnnlDesc();
    }
    if (wei != rhs.wei) {
        result = result && wei && rhs.wei && wei->getDnnlDesc() == rhs.wei->getDnnlDesc();
    }
    if (bias != rhs.bias) {
        result = result && bias && rhs.bias && bias->getDnnlDesc() == rhs.bias->getDnnlDesc();
    }
    if (dst != rhs.dst) {
        result = result && dst && rhs.dst && dst->getDnnlDesc() == rhs.dst->getDnnlDesc();
    }

    result =
        result && *attr.get() == *rhs.attr.get() && sparseWeights == rhs.sparseWeights && modelType == rhs.modelType;

    return result;
}

std::shared_ptr<DnnlFCPrimitive> DnnlFCPrimitive::create(const MemoryArgs& memory,
                                                         const FCAttrs& attrs,
                                                         const ExecutorContext::CPtr& context,
                                                         const DnnlShapeAgnosticDataPtr& shapeAgnosticData) {
    const auto& srcDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_SRC)->getDescPtr());
    const auto& weiDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_WEI)->getDescPtr());
    const auto& biaDesc = MemoryDescUtils::convertToDnnlMemoryDesc(
        shapeAgnosticData->m_primAttrs.cpuArgs.count(DNNL_ARG_BIAS) != 0U
            ? shapeAgnosticData->m_primAttrs.cpuArgs.at(DNNL_ARG_BIAS)->getDescPtr()
            : memory.at(ARG_BIAS)->getDescPtr());
    const auto& dstDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_DST)->getDescPtr());

    Key dnnlFCKey{srcDesc,
                  weiDesc,
                  biaDesc,
                  dstDesc,
                  shapeAgnosticData->m_primAttrs.attr,
                  attrs.sparseWeights,
                  attrs.modelType};

    auto builder = [&context](const Key& dnnlKey) {
        return std::make_shared<DnnlFCPrimitive>(dnnlKey,
                                                 context->getEngine(),
                                                 context->getThreadPool(),
                                                 context->getImplPriorities());
    };

    auto runtimeCache = context->getRuntimeCache();
    const auto result = runtimeCache->getOrCreate(dnnlFCKey, builder);
    const auto& primitive = result.first;
    assert(primitive);

    return primitive;
}

DnnlMemoryDescPtr DnnlFCPrimitive::makeTransposedWeightDescriptor(const DnnlMemoryDescPtr& srcDesc,
                                                                  [[maybe_unused]] const DnnlMemoryDescPtr& dstDesc,
                                                                  const FCAttrs& attrs) {
    if (!attrs.weightsNonTransposed) {
        return srcDesc;
    }

    const auto& weiDesc = srcDesc->getDnnlDesc();
    auto wDims = weiDesc.get_dims();
    dnnl::memory::dims wDims2D = reshapeDownToRank<2>(wDims);

    const auto transposedWeiDesc = dnnl::memory::desc{wDims2D, weiDesc.get_data_type(), dnnl::memory::format_tag::ba};

    return DnnlExtensionUtils::makeDescriptor(transposedWeiDesc);
}

bool DnnlFCPrimitive::useWeightsDecompressionImpl(const ov::element::Type inputType,
                                                  const ov::element::Type weightsType,
                                                  const ov::intel_cpu::Config::ModelType modelType) {
    if (ov::with_cpu_x86_avx2()) {
        if (any_of(inputType, f32, bf16) && any_of(weightsType, u8, i8, nf4, u4, i4, f4e2m1, u2, u3)) {
            return true;
        }

        if (modelType == ov::intel_cpu::Config::ModelType::LLM) {
            // f16c kernel saves memory footprint with additional decompression computational overhead
            // which is only meaningful on LLM with small batch-size.
            // TODO: fall-back to use f32 weights on large batch-size
            if (inputType == f32 && any_of(weightsType, f16, bf16)) {
                return true;
            }
        }
    }
    return false;
}

static bool useDynamicQuantizationImpl(size_t dqGroupSize,
                                       const MemoryDescPtr& srcDesc,
                                       const MemoryDescPtr& weightsDesc,
                                       const MemoryArgs& memory) {
    if (dqGroupSize == 0) {
        return false;
    }

    // BF16 dynamic-quant path requires native x86 BF16 HW support (AVX512_BF16) AND an
    // AVX512-VNNI impl in oneDNN (only avx512_core_vnni instance is registered for bf16 src).
    const auto srcPrecision = srcDesc->getPrecision();
    if (srcPrecision == ov::element::bf16) {
        if (!ov::with_cpu_x86_bfloat16()) {
            return false;
        }
        // On AMX-capable HW, AMX BF16 TMUL outperforms VNNI int8 dyn-quant for bf16 src.
        // Disable the bf16 dyn-quant entry here so the AMX BF16 path stays in use.
        if (ov::with_cpu_x86_avx512_core_amx()) {
            return false;
        }
    } else if (srcPrecision == ov::element::f32) {
        if (!ov::with_cpu_x86_avx2_vnni() && !ov::with_cpu_x86_avx512_core_vnni()) {
            return false;
        }
    } else {
        return false;
    }

    MemoryCPtr zpPtr =
        memory.count(ARG_WEI | ARG_ATTR_ZERO_POINTS) ? memory.at(ARG_WEI | ARG_ATTR_ZERO_POINTS) : nullptr;
    // For dynamic quantization, VNNI accumulation requires weight to be unsigned.
    // To support dynamic quantization with weights symmetrically quantized as i8/i4
    // w/o zero-point, we will transform weight to u8/u4 weight with zp 128/8.
    if (none_of(weightsDesc->getPrecision(), ov::element::u8, ov::element::u4, ov::element::u2, ov::element::u3) &&
        !((any_of(weightsDesc->getPrecision(), ov::element::i8, ov::element::i4) && !zpPtr))) {
        return false;
    }
    if (zpPtr) {
        const auto zpPrecision = zpPtr->getDesc().getPrecision();
        // u3 weights come with i8 zero points. Dynamic quantization converts the zero points to u8,
        // which is lossless only when none of them is negative.
        const bool u3NonNegativeI8Zp = weightsDesc->getPrecision() == ov::element::u3 &&
                                       zpPrecision == ov::element::i8 && utils::isNonNegativeI8(*zpPtr);
        if (none_of(zpPrecision,
                    ov::element::u8,
                    ov::element::u4,
                    ov::element::u2,
                    ov::element::u3,
                    ov::element::dynamic) &&
            !u3NonNegativeI8Zp) {
            return false;
        }
    }

    const size_t simdWidth = 16;
    if (dqGroupSize % simdWidth) {
        return false;
    }
    // U3 requires dqGroupSize to be a multiple of 32, because horizontally a 32-bit SIMD lane contains 4 u8,
    // while vertically 3 u8 in the same horizontal position of the 3 vector registers work together to produce
    // all the 8 elements in a u3 tight pack group. So we get 4 x 8 = 32 elements for vnni dot product that
    // correspond to 32 elements in IC dimension.
    if (weightsDesc->getPrecision() == ov::element::u3 && (dqGroupSize % 32) != 0U) {
        return false;
    }

    MemoryCPtr scalesPtr = memory.count(ARG_WEI | ARG_ATTR_SCALES) ? memory.at(ARG_WEI | ARG_ATTR_SCALES) : nullptr;
    size_t ic = weightsDesc->getShape().getStaticDims()[1];

    if (ic < simdWidth) {
        return false;
    }

    if (ic < dqGroupSize) {
        return false;
    }

    if (scalesPtr && scalesPtr->getShape().getRank() != 1) {
        auto scalesDims = scalesPtr->getShape().getStaticDims();
        auto groupsNum = scalesDims[1];
        size_t groupSize = ic / groupsNum;
        if (groupsNum != 1 && groupSize % dqGroupSize) {
            return false;
        }
    }

    if (zpPtr && zpPtr->getShape().getRank() != 1) {
        auto zpDims = zpPtr->getShape().getStaticDims();
        auto groupsNum = zpDims[1];
        size_t groupSize = ic / groupsNum;
        if (groupsNum != 1 && groupSize % dqGroupSize) {
            return false;
        }
    }

    return true;
}

// On ARM, ConvertFullyConnectedBias moves bias before dequantization in accumulator units,
// whereas oneDNN applies weight scales before adding bias. Pre-scale accumulator bias into f32.
static MemoryPtr scaleAccumulatorBias(const MemoryPtr& biasMem,
                                      const std::vector<float>& dqScales,
                                      const dnnl::engine& engine) {
    const auto biasCount = biasMem->getDesc().getShape().getElementsCount();
    OPENVINO_ASSERT(dqScales.size() == 1U || dqScales.size() == biasCount,
                    "Unexpected dqScales size: ",
                    dqScales.size(),
                    ", expected 1 or ",
                    biasCount);

    DnnlBlockedMemoryDesc scaledBiasDesc(ov::element::f32, biasMem->getShape());
    auto scaledBiasMem = std::make_shared<Memory>(engine, scaledBiasDesc);
    auto* dst = scaledBiasMem->getDataAs<float>();

    const auto biasPrc = biasMem->getPrecision();
    if (biasPrc == ov::element::i32) {
        const auto* src = biasMem->getDataAs<const int32_t>();
        for (size_t i = 0; i < biasCount; ++i) {
            const float scale = dqScales.size() > 1U ? dqScales[i] : dqScales[0];
            dst[i] = static_cast<float>(static_cast<double>(src[i]) * static_cast<double>(scale));
        }
    } else if (biasPrc == ov::element::f32) {
        const auto* src = biasMem->getDataAs<const float>();
        for (size_t i = 0; i < biasCount; ++i) {
            const float scale = dqScales.size() > 1U ? dqScales[i] : dqScales[0];
            dst[i] = src[i] * scale;
        }
    } else {
        cpu_parallel_convert(biasMem->getData(), dst, biasPrc, ov::element::f32, biasCount);
        for (size_t i = 0; i < biasCount; ++i) {
            const float scale = dqScales.size() > 1U ? dqScales[i] : dqScales[0];
            dst[i] *= scale;
        }
    }

    return scaledBiasMem;
}

static DnnlPrimitiveAttrs createPrimitiveAttrs(const FCAttrs& attrs,
                                               const MemoryArgs& memory,
                                               const ExecutorContext::CPtr& context,
                                               bool useDynamicQuantization) {
    const auto& srcDesc = memory.at(ARG_SRC)->getDescPtr();
    const auto& weiDesc = memory.at(ARG_WEI)->getDescPtr();
    const auto& dstDesc = memory.at(ARG_DST)->getDescPtr();

    const auto& originalDims = dstDesc->getShape().getMinDims();
    const auto& dims = reshapeDownToRank<2>(originalDims);

    auto isINT8 =
        any_of(srcDesc->getPrecision(), ov::element::u8, ov::element::i8) && weiDesc->getPrecision() == ov::element::i8;
    auto outputDataType = DnnlExtensionUtils::ElementTypeToDataType(dstDesc->getPrecision());

    DnnlPostOpsComposer dnnlpoc(attrs.postOps,
                                context->getEngine(),
                                dims,
                                dims.size() - 1,
                                isINT8,
                                1 << 0,
                                memory,
                                outputDataType,
                                attrs.dqScales,
                                PostOpsMode::Original,
                                false);

    if (auto it = memory.find(ARG_WEI | ARG_ATTR_SCALES); it != memory.end()) {
        auto dstPrc = it->second->getPrecision();
        if (dstPrc != f8e8m0 || useDynamicQuantization) {
            dstPrc = ov::element::f32;
        }

        dnnlpoc.appendDecompressionScalesLegacy(it->second, !attrs.weightsNonTransposed, dstPrc);
    }

    if (auto it = memory.find(ARG_WEI | ARG_ATTR_ZERO_POINTS); it != memory.end()) {
        auto dstPrc = useDynamicQuantization ? ov::element::u8 : ov::element::f32;
        dnnlpoc.appendDecompressionZeroPointsLegacy(it->second, !attrs.weightsNonTransposed, dstPrc);
    }

    if (useDynamicQuantization) {
        auto wei_precision = weiDesc->getPrecision();
        bool is_symmetric_weights = any_of(wei_precision, ov::element::i8, ov::element::i4);
        if (is_symmetric_weights) {
            // dynamic Quantization needs unsigned quantized weights, conversion from i8/i4 to u8/u4 by adding 128/8
            // introduces 128/8 as zero-points.
            uint8_t zp_value = (wei_precision == ov::element::i8) ? 128 : 8;
            DnnlBlockedMemoryDesc zpMemoryDesc(ov::element::u8, Shape({1}));
            auto decompressionSubtractPtr = std::make_shared<Memory>(context->getEngine(), zpMemoryDesc, &zp_value);
            dnnlpoc.appendDecompressionZeroPointsLegacy(decompressionSubtractPtr,
                                                        !attrs.weightsNonTransposed,
                                                        ov::element::u8);
        }
        dnnlpoc.setDynamicQuantizationParams(attrs.dynamicQuantizationGroupSize);
    }

    auto primAttrs = dnnlpoc.compose();

    const auto& biasMem = memory.at(ARG_BIAS);
    if (isINT8 && !attrs.dqScales.empty() && !biasMem->getDesc().empty()) {
        auto scaledBiasMem = scaleAccumulatorBias(biasMem, attrs.dqScales, context->getEngine());
        primAttrs.cpuArgs[DNNL_ARG_BIAS] = scaledBiasMem;
        primAttrs.dnnlArgs[DNNL_ARG_BIAS] = scaledBiasMem->getPrimitive();
    }

    return primAttrs;
}

static dnnl::memory::desc normalizeDescriptor(const dnnl::memory::desc& desc) {
    const auto& dims = desc.get_dims();

    if (dims.size() > 2) {
        return desc.reshape(reshapeDownToRank<2>(dims));
    }

    return desc;
}

static dnnl::inner_product_forward::primitive_desc createDescriptorInternal(const dnnl::memory::desc& inputDesc,
                                                                            const dnnl::memory::desc& weightDesc,
                                                                            const dnnl::memory::desc& biasDesc,
                                                                            const dnnl::memory::desc& outputDesc,
                                                                            const dnnl::primitive_attr& attr,
                                                                            const dnnl::engine& engine,
                                                                            const bool useSparseWeights,
                                                                            const bool useWeightsDecompression) {
    const auto normalizedInputDesc = normalizeDescriptor(inputDesc);
    const auto normalizedOutputDesc = normalizeDescriptor(outputDesc);
    const auto normalizedWeightDesc = normalizeDescriptor(weightDesc);

    const auto indt = normalizedInputDesc.get_data_type();
    auto wdt = indt;

    if (useWeightsDecompression) {
        wdt = normalizedWeightDesc.get_data_type();

        // dynamic quantization with symmetric quantized weights needs unsigned weights
        uint64_t dynQuantGroupSize = 0;
        attr.get_src_dyn_quant_params(dynQuantGroupSize);
        if (dynQuantGroupSize > 0) {
            if (wdt == dnnl::memory::data_type::s8) {
                wdt = memory::data_type::u8;
            }
            if (wdt == dnnl::memory::data_type::s4) {
                wdt = memory::data_type::u4;
            }
        }
    } else if (any_of(indt, dnnl::memory::data_type::u8, dnnl::memory::data_type::s8)) {
        wdt = memory::data_type::s8;
    }

    const dnnl::memory::desc weightsDesc =
        useSparseWeights ? dnnl::memory::desc::packed_v0(normalizedWeightDesc.get_dims(), wdt)
                         : dnnl::memory::desc(normalizedWeightDesc.get_dims(), wdt, memory::format_tag::any);

    return {engine,
            dnnl::prop_kind::forward_inference,
            normalizedInputDesc,
            weightsDesc,
            biasDesc,
            normalizedOutputDesc,
            attr};
}

static primitive_desc createPrimitiveDesc(const dnnl::memory::desc& inputDesc,
                                          const dnnl::memory::desc& weightDesc,
                                          const dnnl::memory::desc& biasDesc,
                                          const dnnl::memory::desc& outputDesc,
                                          const dnnl::primitive_attr& attr,
                                          const dnnl::engine& engine,
                                          const std::vector<impl_desc_type>& implPriorities,
                                          const bool useSparseWeights,
                                          const bool useWeightsDecompression) {
    auto prim_desc = createDescriptorInternal(inputDesc,
                                              weightDesc,
                                              biasDesc,
                                              outputDesc,
                                              attr,
                                              engine,
                                              useSparseWeights,
                                              useWeightsDecompression);
    OPENVINO_ASSERT(prim_desc, "Failed to create inner_product primitive descriptor");
    auto first_desc = dnnl::inner_product_forward::primitive_desc(prim_desc.get());

    const bool found = DnnlExtensionUtils::find_implementation(prim_desc, [&](impl_desc_type implType) {
        return contains(implPriorities, implType);
    });

    if (found) {
        return std::move(prim_desc);
    }

    return std::move(first_desc);
}

static VectorDims makeDummyInputDims(const Shape& inShape, const Shape& wShape) {
    const auto& weightDims = wShape.getStaticDims();

    auto inMinDims = inShape.getMinDims();
    auto inMaxDims = inShape.getMaxDims();
    inMinDims.back() = weightDims.back();
    inMaxDims.back() = weightDims.back();

    return MemoryDescUtils::makeDummyShape(Shape(inMinDims, inMaxDims)).getStaticDims();
}

static VectorDims makeDummyOutputDims(const VectorDims& inShape, const VectorDims& wShape, const size_t out_rank) {
    size_t activationRank = inShape.size();
    size_t channelRank = wShape.size() - 1;
    // activation   weight    output_shape
    // NCHW         CoCHW     NCo
    // TNC          CoC       TNCo
    // NC           CoC       NCo
    VectorDims outputShape(out_rank, 1);
    // set Co
    outputShape.back() = wShape[0];
    // set batch dims
    size_t batchRank = activationRank - channelRank;
    size_t startIdx = out_rank - batchRank - 1;
    for (size_t i = 0; i < batchRank; i++) {
        outputShape[i + startIdx] = inShape[i];
    }

    return outputShape;
}

DnnlShapeAgnosticDataPtr DnnlFCPrimitive::createShapeAgnosticData(const FCAttrs& attrs,
                                                                  const MemoryArgs& memory,
                                                                  const ExecutorContext::CPtr& context,
                                                                  const bool cacheWeights) {
    DEBUG_LOG("Creating shape agnostic data");
    auto srcDesc = memory.at(ARG_SRC)->getDescPtr();
    const auto& weiDesc = memory.at(ARG_WEI)->getDescPtr();
    auto dstDesc = memory.at(ARG_DST)->getDescPtr();

    const auto useWeightsDecompression =
        useWeightsDecompressionImpl(srcDesc->getPrecision(), weiDesc->getPrecision(), attrs.modelType);
    const auto useDynamicQuantization =
        useWeightsDecompression &&
        useDynamicQuantizationImpl(attrs.dynamicQuantizationGroupSize, srcDesc, weiDesc, memory);

    const auto postOpData = createPrimitiveAttrs(attrs, memory, context, useDynamicQuantization);
    const auto& biasDesc = postOpData.cpuArgs.count(DNNL_ARG_BIAS) != 0U
                               ? postOpData.cpuArgs.at(DNNL_ARG_BIAS)->getDescPtr()
                               : memory.at(ARG_BIAS)->getDescPtr();

    if (!cacheWeights) {
        return std::make_shared<DnnlShapeAgnosticData>(postOpData);
    }

    if (srcDesc->getShape().isDynamic()) {
        const auto& inShape = srcDesc->getShape();
        const auto& wShape = weiDesc->getShape();
        const auto& inDymmyDims = makeDummyInputDims(inShape, wShape);
        srcDesc = srcDesc->cloneWithNewDims(inDymmyDims);
        const auto& outDymmyDims =
            makeDummyOutputDims(inDymmyDims, wShape.getStaticDims(), dstDesc->getShape().getRank());
        dstDesc = dstDesc->cloneWithNewDims(outDymmyDims);
    }

    const dnnl::memory::desc srcDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(srcDesc)->getDnnlDesc();
    const dnnl::memory::desc weiDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiDesc)->getDnnlDesc();
    const dnnl::memory::desc dstDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(dstDesc)->getDnnlDesc();
    const dnnl::memory::desc biaDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(biasDesc)->getDnnlDesc();

    const auto useSparseWeights = attrs.sparseWeights;
    const auto primDesc = createPrimitiveDesc(srcDnnlDesc,
                                              weiDnnlDesc,
                                              biaDnnlDesc,
                                              dstDnnlDesc,
                                              postOpData.attr,
                                              context->getEngine(),
                                              context->getImplPriorities(),
                                              useSparseWeights,
                                              useWeightsDecompression);

    const auto weightsDesc = DnnlExtensionUtils::makeDescriptor(primDesc.weights_desc());
    auto originalWeightsDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiDesc);

    originalWeightsDesc = makeTransposedWeightDescriptor(originalWeightsDesc, weightsDesc, attrs);

    // ignore the result since we just need to put the packed weights into the cache
    (void)utils::prepareWeightsMemory(originalWeightsDesc,
                                      weightsDesc,
                                      memory.at(ARG_WEI),
                                      context,
                                      useDynamicQuantization);

    const auto defaultImpType = parse_impl_name(primDesc.impl_info_str());

    return std::make_shared<DnnlShapeAgnosticData>(postOpData, defaultImpType);
}

static impl_desc_type implTypeFromPrimDesc(const dnnl::primitive_desc& primDesc) {
    const auto implType = parse_impl_name(primDesc.impl_info_str());
    if (implType == ov::intel_cpu::brgemm_avx512_amx &&
        primDesc.weights_desc().get_format_kind() == memory::format_kind::sparse) {
        return ov::intel_cpu::brgemm_sparse_avx512_amx;
    }

    return implType;
}

DnnlFCPrimitive::DnnlFCPrimitive(const Key& key,
                                 const dnnl::engine& engine,
                                 const std::shared_ptr<ThreadPool>& threadPool,
                                 const std::vector<impl_desc_type>& implPriorities)
    : m_stream(make_stream(engine, threadPool)),
      m_primDesc(createPrimitiveDesc(
          key.src->getDnnlDesc(),
          key.wei->getDnnlDesc(),
          key.bias->getDnnlDesc(),
          key.dst->getDnnlDesc(),
          key.attr,
          engine,
          implPriorities,
          key.sparseWeights,
          useWeightsDecompressionImpl(key.src->getPrecision(), key.wei->getPrecision(), key.modelType))),
      m_implType(implTypeFromPrimDesc(m_primDesc)),
      m_srcDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.src_desc())),
      m_weiDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.weights_desc())),
      m_dstDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.dst_desc())),
      m_scratchPadDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.scratchpad_desc())),
      m_prim(primitive(m_primDesc)) {}

void DnnlFCPrimitive::execute(const dnnl_primitive_args& primArgs) const {
    m_prim.execute(m_stream, primArgs);
}

}  // namespace ov::intel_cpu
