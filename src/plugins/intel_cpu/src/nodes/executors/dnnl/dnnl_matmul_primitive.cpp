// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "nodes/executors/dnnl/dnnl_matmul_primitive.hpp"

#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <cassert>
#include <common/c_types_map.hpp>
#include <common/primitive_attr.hpp>
#include <common/primitive_hashing.hpp>
#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <optional>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "dnnl_postops_composer.h"
#include "dnnl_utils.hpp"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "memory_desc/dnnl_blocked_memory_desc.h"
#include "memory_desc/dnnl_memory_desc.h"
#include "nodes/executors/dnnl/dnnl_aliases.hpp"
#include "nodes/executors/dnnl/dnnl_matmul_batch_fold.hpp"
#include "nodes/executors/dnnl/dnnl_shape_agnostic_data.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/matmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "post_ops.hpp"
#include "thread_pool_imp.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <cpu/x64/cpu_isa_traits.hpp>
#endif
#if defined(OPENVINO_ARCH_X86_64)
#    include "utils/precision_support.h"
#endif

namespace ov::intel_cpu {

using namespace dnnl;
using namespace ov::element;
using namespace executor;

// @todo rewrite using hash_builder
size_t DnnlMatMulPrimitive::Key::hash() const {
    using namespace dnnl::impl;
    using namespace dnnl::impl::primitive_hashing;

    size_t seed = 0;

    for (const auto& ptr : {src, wei, bias, dst}) {
        if (ptr) {
            seed = hash_combine(seed, get_md_hash(*ptr->getDnnlDesc().get()));
        }
    }

    seed = hash_combine(seed, get_attr_hash(*attr.get()));
    seed = hash_combine(seed, implType);
    for (const auto type : implPriorities) {
        seed = hash_combine(seed, type);
    }
    seed = hash_combine(seed, transposeA);
    seed = hash_combine(seed, transposeB);
    seed = hash_combine(seed, fcSemantic);
    seed = hash_combine(seed, colMajorSrc);

    return seed;
}

bool DnnlMatMulPrimitive::Key::operator==(const Key& rhs) const {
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

    result = result && *attr.get() == *rhs.attr.get() && implType == rhs.implType &&
             implPriorities == rhs.implPriorities && fcSemantic == rhs.fcSemantic && transposeA == rhs.transposeA &&
             transposeB == rhs.transposeB && colMajorSrc == rhs.colMajorSrc;

    return result;
}

template <typename dimsType>
static dimsType normalizeToRank(const dimsType& vec, size_t rank) {
    if (vec.size() == rank || vec.empty()) {
        return vec;
    }

    dimsType result;
    result.reserve(rank);

    for (size_t i = vec.size(); i < rank; ++i) {
        result.push_back(1);
    }

    result.insert(result.end(), vec.begin(), vec.end());

    return result;
}

#if defined(OV_CPU_WITH_ACL)
// Whether a folded MatMul runs with a column-major copy of src. With transposed weights (the key of attention,
// stored [N, K]) and row-major src, ACL transposes and repacks all of the weights on every call. With src also
// column-major, oneDNN computes (B * A)^T instead: it reads the weights in place and only transposes the small
// [M, N] result. Copying src (M * K elements) is cheaper than transposing the weights (N * K) when
// M * (N + K) <= N * K, which also satisfies oneDNN's own condition for (B * A)^T, M * N <= K * (M + N)
// (acl_matmul_utils.cpp). In f16, the (B * A)^T GEMM itself is slower for small weights: it wins from about 65536
// weights elements (measured on Apple M5). With one row, oneDNN takes (B * A)^T by itself.
static bool useColMajorSrc(const MatMulAttrs& attrs, const MatMulBatchFold& descs) {
    if (!attrs.transposeB || attrs.transposeA) {
        return false;
    }
    const auto dataType = descs.src.get_data_type();
    if (none_of(dataType, memory::data_type::f32, memory::data_type::f16)) {
        return false;
    }
    const auto& srcDims = descs.src.get_dims();  // [B, M, K]
    const auto& weiDims = descs.wei.get_dims();  // [B, N, K]
    const auto m = srcDims[1];
    const auto k = srcDims[2];
    const auto n = weiDims[1];
    constexpr memory::dim minF16WeightsElements = 65536;
    return m >= 2 && m * (n + k) <= n * k && (dataType != memory::data_type::f16 || n * k >= minF16WeightsElements);
}
#endif

// Folds the batch dimensions of a MatMul that oneDNN's ACL matmul rejects (more than four dimensions, or a partial
// batch broadcast such as grouped-query attention; see foldMatMulBatchDims). Without the fold, oneDNN falls back to a
// reference implementation on ARM (the reference GEMM in f32, unless its SVE BRGEMM takes it; the reference matmul in
// f16). The folded descriptors describe the same memory, so the memory binding does not change. Not folded:
// - with a bias, which ACL rejects at any rank;
// - with binary post-ops, scales or zero points, whose descriptors follow the original dims;
// - on the FullyConnected path, whose constant weights are prepacked for the original descriptors;
// - f32 query-key products with 2 to 4 rows, and tiny f16 products, which can run slower on ACL (see the end of the
//   function).
static std::optional<MatMulBatchFold> foldBatchDims(const MatMulAttrs& attrs,
                                                    const dnnl::primitive_attr& attr,
                                                    const dnnl::memory::desc& src,
                                                    const dnnl::memory::desc& wei,
                                                    const dnnl::memory::desc& dst,
                                                    const dnnl::memory::desc& bias) {
    if (attrs.fcSemantic || attrs.constantWeights || !bias.is_zero()) {
        return std::nullopt;
    }
    using smask_t = dnnl::impl::primitive_attr_t::skip_mask_t;
    if (!attr.get()->has_default_values(smask_t::post_ops | smask_t::accumulation_mode | smask_t::fpmath_mode)) {
        return std::nullopt;
    }
    const auto ops = attr.get_post_ops();
    for (int i = 0; i < ops.len(); ++i) {
        if (ops.kind(i) != dnnl::primitive::kind::eltwise) {
            return std::nullopt;
        }
    }
    auto fold = foldMatMulBatchDims(src, wei, dst, attrs.transposeA);
#if defined(OV_CPU_WITH_ACL)
    // An f32 query-key product with 2 to 4 rows (decode: the query heads of one key/value head) and the key stored
    // [N, K] runs slower on ACL than on the reference GEMM, because ACL transposes the whole key on every call
    // (measured on Apple M5). Keep these unfolded unless they run with a column-major src (see useColMajorSrc). With
    // one row, oneDNN takes (B * A)^T by itself, as its src is then both row- and column-major.
    constexpr memory::dim maxSlowTransposedRows = 4;
    if (fold && src.get_data_type() == memory::data_type::f32 && attrs.transposeB && !attrs.transposeA) {
        const auto rows = fold->src.get_dims()[1];
        if (rows > 1 && rows <= maxSlowTransposedRows && !useColMajorSrc(attrs, *fold)) {
            return std::nullopt;
        }
    }
    // On tiny f16 products, ACL's overhead per call can outweigh its gain over the reference matmul. The break-even
    // point grows with the number of threads (measured on Neoverse V2: at most 512 multiply-adds with 1 thread, 1024
    // with 4, 8192 with 16). This is the one for 16 threads: with fewer, some products left unfolded would be faster
    // on ACL.
    constexpr memory::dim minF16MultiplyAdds = 8192;
    if (fold && src.get_data_type() == memory::data_type::f16) {
        const auto k = fold->src.get_dims()[attrs.transposeA ? 1 : 2];
        const auto dstDims = fold->dst.get_dims();  // [B, M, N]
        if (dstDims[0] * dstDims[1] * dstDims[2] * k < minF16MultiplyAdds) {
            return std::nullopt;
        }
    }
#endif
    return fold;
}

std::shared_ptr<DnnlMatMulPrimitive> DnnlMatMulPrimitive::create(const MemoryArgs& memory,
                                                                 const MatMulAttrs& attrs,
                                                                 const ExecutorContext::CPtr context,
                                                                 const DnnlShapeAgnosticDataPtr& shapeAgnosticData) {
    auto srcDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_SRC)->getDescPtr());
    auto weiDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_WEI)->getDescPtr());
    const auto biaDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_BIAS)->getDescPtr());
    auto dstDesc = MemoryDescUtils::convertToDnnlMemoryDesc(memory.at(ARG_DST)->getDescPtr());
    const auto& primAttr = shapeAgnosticData->m_primAttrs.attr;
    bool colMajorSrc = false;
    const auto fold = foldBatchDims(attrs,
                                    primAttr,
                                    srcDesc->getDnnlDesc(),
                                    weiDesc->getDnnlDesc(),
                                    dstDesc->getDnnlDesc(),
                                    biaDesc->getDnnlDesc());
    if (fold) {
        srcDesc = DnnlExtensionUtils::makeDescriptor(fold->src);
        weiDesc = DnnlExtensionUtils::makeDescriptor(fold->wei);
        dstDesc = DnnlExtensionUtils::makeDescriptor(fold->dst);
#if defined(OV_CPU_WITH_ACL)
        colMajorSrc = useColMajorSrc(attrs, *fold);
#endif
    }
    // The implementation type was chosen in createShapeAgnosticData, on dummy shapes when they are dynamic. When the
    // fold decision here differs, it was chosen for another problem, so it is chosen again for this one. No packed
    // weights depend on it: problems with attrs.constantWeights (FullyConnected) are never folded. Undef leaves the
    // choice to the node's priorities, so they join the key of the runtime cache, which nodes share.
    const auto defaultImplType =
        fold.has_value() == shapeAgnosticData->m_batchFolded ? shapeAgnosticData->m_implType : impl_desc_type::undef;

    Key dnnlMatMulKey{
        srcDesc,
        weiDesc,
        biaDesc,
        dstDesc,
        primAttr,
        defaultImplType,
        defaultImplType == impl_desc_type::undef ? context->getImplPriorities() : std::vector<impl_desc_type>{},
        attrs.transposeA,
        attrs.transposeB,
        attrs.fcSemantic,
        colMajorSrc};

    auto builder = [&context, defaultImplType](const Key& dnnlKey) {
        return std::make_shared<DnnlMatMulPrimitive>(dnnlKey,
                                                     context->getEngine(),
                                                     context->getThreadPool(),
                                                     context->getImplPriorities(),
                                                     defaultImplType);
    };

    auto runtimeCache = context->getRuntimeCache();
    const auto result = runtimeCache->getOrCreate(dnnlMatMulKey, builder);
    const auto& primitive = result.first;
    assert(primitive);

    return primitive;
}

DnnlMemoryDescPtr DnnlMatMulPrimitive::makeTransposedWeightDescriptor(const DnnlMemoryDescPtr& srcDesc,
                                                                      const DnnlMemoryDescPtr& dstDesc,
                                                                      const MatMulAttrs& attrs) {
    OPENVINO_ASSERT(attrs.constantWeights, "DnnlMatmulExecutor: constant weights are expected");

    auto getDims = [](const dnnl::memory::desc& desc, const bool transpose) {
        auto dims = desc.get_dims();
        if (transpose) {
            std::swap(dims[dims.size() - 1], dims[dims.size() - 2]);
        }

        return dims;
    };

    auto getFormat = [](const size_t rank, const bool transpose) {
        switch (rank) {
        case 2:
            return transpose ? dnnl::memory::format_tag::ab : dnnl::memory::format_tag::ba;
        case 3:
            return transpose ? dnnl::memory::format_tag::abc : dnnl::memory::format_tag::acb;
        default:
            OPENVINO_THROW("DnnlMatmulExecutor: unsupported weights rank: ", rank);
        }
    };

    const auto& weiDesc = srcDesc->getDnnlDesc();
    const auto wDataType = weiDesc.get_data_type();
    /* in case the second input is constant we can transpose weights beforehand
     * and avoid transposition during execution */
    const auto wDims = getDims(weiDesc, attrs.transposeB);
    /**
     * We need to transpose weights in two scenarios:
     * - dnnl matmul is used as FullyConnected executor and weights are not transposed yet (optimization to pack weights
     *   in one step)
     * - dnnl mamtul is used as MatMul executor with transposeB equal to true. This case is just theoretical since
     *   currently we always convert MatMul operation with constant second input to FullyConnected operation.
     */
    const bool transpose = attrs.fcSemantic ? attrs.weightsNonTransposed : attrs.transposeB;
    const auto format = getFormat(weiDesc.get_ndims(), transpose);
    const auto transposedWeiDesc = dnnl::memory::desc{wDims, wDataType, format};

    const auto reshapedWeiDesc = transposedWeiDesc.reshape(dstDesc->getDnnlDesc().get_dims());

    return DnnlExtensionUtils::makeDescriptor(reshapedWeiDesc);
}

static DnnlPrimitiveAttrs createPrimitiveAttrs(const MatMulAttrs& attrs,
                                               const MemoryArgs& memory,
                                               const ExecutorContext::CPtr& context,
                                               bool useWeightsDecompression,
                                               bool weightsNonTransposed) {
    const auto& srcDesc = memory.at(ARG_SRC)->getDescPtr();
    const auto& weiDesc = memory.at(ARG_WEI)->getDescPtr();
    const auto& dstDesc = memory.at(ARG_DST)->getDescPtr();

    const auto& originalDims = dstDesc->getShape().getMinDims();
    const auto& dims = originalDims;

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
                                attrs.dqScales);

    if (memory.count(ARG_WEI | ARG_ATTR_SCALES) != 0U) {
        const auto maxRank =
            std::max({srcDesc->getShape().getRank(), weiDesc->getShape().getRank(), dstDesc->getShape().getRank()});
        const auto normWeiDims = normalizeToRank(weiDesc->getShape().getStaticDims(), maxRank);
        if (auto it = memory.find(ARG_WEI | ARG_ATTR_SCALES); it != memory.end()) {
            auto dstPrc = ov::element::f32;
            dnnlpoc.appendDecompressionScales(it->second, !weightsNonTransposed, dstPrc, normWeiDims);
        }
        if (auto it = memory.find(ARG_WEI | ARG_ATTR_ZERO_POINTS); it != memory.end()) {
            // TODO: clarify oneDNN requirements on ZP precision
            auto zp = it->second;
            auto zpPrc = zp->getPrecision();
            auto dstPrc = any_of(zpPrc, i32, i8, u8, i4, u4) ? zpPrc : i32;
            dnnlpoc.appendDecompressionZeroPoints(zp, !weightsNonTransposed, dstPrc, normWeiDims);
        }
    }

    auto primAttrs = dnnlpoc.compose();
    if (useWeightsDecompression) {
        primAttrs.attr.set_fpmath_mode(fpmath_mode::any, true);
    }
    // by default fp16 matmul ACL kernels accumulate into fp32
    // the default behaviour is changed by using f16 accumulator to improve performance
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    if (srcDesc->getPrecision() == ov::element::f16 && weiDesc->getPrecision() == ov::element::f16 &&
        dstDesc->getPrecision() == ov::element::f16) {
        primAttrs.attr.set_accumulation_mode(dnnl::accumulation_mode::f16);
    }
#endif

    return primAttrs;
}

static dnnl::matmul::primitive_desc createDescriptorInternalAsFc(const dnnl::memory::desc& inputDesc,
                                                                 const dnnl::memory::desc& weightDesc,
                                                                 const dnnl::memory::desc& biasDesc,
                                                                 const dnnl::memory::desc& outputDesc,
                                                                 const dnnl::primitive_attr& attr,
                                                                 const dnnl::engine& engine,
                                                                 const bool useWeightsDecompression,
                                                                 const bool allowEmpty) {
    auto weiDims = weightDesc.get_dims();
    std::swap(weiDims[weiDims.size() - 1], weiDims[weiDims.size() - 2]);

    const auto maxRank =
        std::max({inputDesc.get_ndims(), weightDesc.get_ndims(), biasDesc.get_ndims(), outputDesc.get_ndims()});
    const auto inpDims = normalizeToRank(inputDesc.get_dims(), maxRank);
    const auto biaDims = normalizeToRank(biasDesc.get_dims(), maxRank);
    const auto outDims = normalizeToRank(outputDesc.get_dims(), maxRank);
    weiDims = normalizeToRank(weiDims, maxRank);

    const dnnl::memory::desc inputsDesc = inputDesc.reshape(inpDims);
    const dnnl::memory::desc outputsDesc = outputDesc.reshape(outDims);
    auto newBiasDesc = !biasDesc.is_zero() ? biasDesc.reshape(biaDims) : biasDesc;

    auto idt = inputDesc.get_data_type();
    auto wdt = idt;
    if (useWeightsDecompression) {
        wdt = weightDesc.get_data_type();
    } else if (any_of(idt, dnnl::memory::data_type::u8, dnnl::memory::data_type::s8)) {
        wdt = memory::data_type::s8;
    }

    const dnnl::memory::desc weightsDesc = dnnl::memory::desc(weiDims, wdt, memory::format_tag::any);

    return {engine, inputsDesc, weightsDesc, newBiasDesc, outputsDesc, attr, allowEmpty};
}

static dnnl::matmul::primitive_desc createDescriptorInternal(const dnnl::memory::desc& inputDesc,
                                                             const dnnl::memory::desc& weightDesc,
                                                             const dnnl::memory::desc& biasDesc,
                                                             const dnnl::memory::desc& outputDesc,
                                                             const dnnl::primitive_attr& attr,
                                                             const dnnl::engine& engine,
                                                             const bool transposeA,
                                                             const bool transposeB,
                                                             const bool allowEmpty) {
    auto transposeDesc = [](const dnnl::memory::desc& md) {
        auto dims = md.get_dims();
        if (dims.size() < 2) {
            return md;
        }

        auto strides = md.get_strides();
        std::swap(dims[dims.size() - 1], dims[dims.size() - 2]);
        std::swap(strides[strides.size() - 1], strides[strides.size() - 2]);

        return dnnl::memory::desc(dims, md.get_data_type(), strides);
    };

    const dnnl::memory::desc& inputDescToUse = transposeA ? transposeDesc(inputDesc) : inputDesc;
    const dnnl::memory::desc& weightDescToUse = transposeB ? transposeDesc(weightDesc) : weightDesc;

    const size_t biasRank = biasDesc.get_ndims();
    const size_t outputRank = outputDesc.get_ndims();
    const dnnl::memory::desc& biasDescToUse = biasRank == outputRank
                                                  ? biasDesc
                                                  : dnnl::memory::desc(normalizeToRank(biasDesc.get_dims(), outputRank),
                                                                       biasDesc.get_data_type(),
                                                                       memory::format_tag::any);

    return {engine, inputDescToUse, weightDescToUse, biasDescToUse, outputDesc, attr, allowEmpty};
}

static dnnl::matmul::primitive_desc createDescriptor(const dnnl::memory::desc& inputDesc,
                                                     const dnnl::memory::desc& weightDesc,
                                                     const dnnl::memory::desc& biasDesc,
                                                     const dnnl::memory::desc& outputDesc,
                                                     const dnnl::primitive_attr& attr,
                                                     const dnnl::engine& engine,
                                                     const bool transposeA,
                                                     const bool transposeB,
                                                     const bool useWeightsDecompression,
                                                     const bool fcSemantic,
                                                     const bool allowEmpty) {
    if (fcSemantic) {
        return createDescriptorInternalAsFc(inputDesc,
                                            weightDesc,
                                            biasDesc,
                                            outputDesc,
                                            attr,
                                            engine,
                                            useWeightsDecompression,
                                            allowEmpty);
    }
    return createDescriptorInternal(inputDesc,
                                    weightDesc,
                                    biasDesc,
                                    outputDesc,
                                    attr,
                                    engine,
                                    transposeA,
                                    transposeB,
                                    allowEmpty);
}

static dnnl::matmul::primitive_desc createDescriptorWithFallback(const dnnl::memory::desc& inputDesc,
                                                                 const dnnl::memory::desc& weightDesc,
                                                                 const dnnl::memory::desc& biasDesc,
                                                                 const dnnl::memory::desc& outputDesc,
                                                                 const dnnl::primitive_attr& attr,
                                                                 const dnnl::engine& engine,
                                                                 const bool transposeA,
                                                                 const bool transposeB,
                                                                 const bool useWeightsDecompression,
                                                                 const bool fcSemantic) {
#if defined(OPENVINO_ARCH_ARM) || defined(OPENVINO_ARCH_ARM64)
    if (attr.get_accumulation_mode() == dnnl::accumulation_mode::f16) {
        if (auto desc = createDescriptor(inputDesc,
                                         weightDesc,
                                         biasDesc,
                                         outputDesc,
                                         attr,
                                         engine,
                                         transposeA,
                                         transposeB,
                                         useWeightsDecompression,
                                         fcSemantic,
                                         true)) {
            return desc;
        }
        auto fallbackAttr = dnnl::primitive_attr(DnnlExtensionUtils::clone_primitive_attr(attr.get()));
        fallbackAttr.set_accumulation_mode(dnnl::accumulation_mode::strict);
        return createDescriptor(inputDesc,
                                weightDesc,
                                biasDesc,
                                outputDesc,
                                fallbackAttr,
                                engine,
                                transposeA,
                                transposeB,
                                useWeightsDecompression,
                                fcSemantic,
                                false);
    }
#endif
    return createDescriptor(inputDesc,
                            weightDesc,
                            biasDesc,
                            outputDesc,
                            attr,
                            engine,
                            transposeA,
                            transposeB,
                            useWeightsDecompression,
                            fcSemantic,
                            false);
}

static primitive_desc createPrimitiveDesc(const dnnl::memory::desc& inputDesc,
                                          const dnnl::memory::desc& weightDesc,
                                          const dnnl::memory::desc& biasDesc,
                                          const dnnl::memory::desc& outputDesc,
                                          const dnnl::primitive_attr& attr,
                                          const dnnl::engine& engine,
                                          const std::vector<impl_desc_type>& implPriorities,
                                          const impl_desc_type defaultImplType,
                                          const bool transposeA,
                                          const bool transposeB,
                                          [[maybe_unused]] const bool useSparseWeights,
                                          const bool useWeightsDecompression,
                                          const bool fcSemantic) {
    auto prim_desc = createDescriptorWithFallback(inputDesc,
                                                  weightDesc,
                                                  biasDesc,
                                                  outputDesc,
                                                  attr,
                                                  engine,
                                                  transposeA,
                                                  transposeB,
                                                  useWeightsDecompression,
                                                  fcSemantic);

    if (defaultImplType == impl_desc_type::undef) {
        struct PrimitiveDescWithPriority {
            dnnl::primitive_desc prim_desc;
            size_t priority = 0UL;
        };

        PrimitiveDescWithPriority prim_desc_w_priority{dnnl::primitive_desc(), implPriorities.size()};
        const bool first_match = implPriorities.front() == impl_desc_type::unknown;

        DnnlExtensionUtils::for_each_implementation(
            prim_desc,
            first_match,
            [&](impl_desc_type implType) {  // is acceptable implementation
                return contains(implPriorities, implType);
            },
            [&](dnnl::primitive_desc& desc) {  // is implementation with highest priority
                const impl_desc_type descImplType = parse_impl_name(desc.impl_info_str());
                const auto it = std::find(implPriorities.begin(), implPriorities.end(), descImplType);
                const size_t priorityId = std::distance(implPriorities.begin(), it);
                const size_t highestPriority = prim_desc_w_priority.priority;
                if (priorityId < highestPriority) {
                    auto desc_copy = dnnl::primitive_desc(DnnlExtensionUtils::clone_primitive_desc(desc.get(true)));
                    prim_desc_w_priority = {std::move(desc_copy), priorityId};
                }
            });

        return prim_desc_w_priority.prim_desc;
    }

    OPENVINO_ASSERT(prim_desc, "Failed to create matmul primitive descriptor");
    auto first_desc = dnnl::matmul::primitive_desc(prim_desc.get());

    const bool found = DnnlExtensionUtils::find_implementation(prim_desc, defaultImplType);

    if (found) {
        return std::move(prim_desc);
    }

    return std::move(first_desc);
}

static std::pair<VectorDims, VectorDims> makeDummyInputDims(const Shape& in0,
                                                            const Shape& in1,
                                                            const Shape& out,
                                                            bool transposeA,
                                                            bool transposeB) {
    OPENVINO_ASSERT(in0.getRank() >= 2 && in1.getRank() >= 2, "Can't create dummy inputs with rank less 2");
    OPENVINO_ASSERT((in0.getRank() == in1.getRank()) && (in1.getRank() == out.getRank()),
                    "Can't create dummy inputs if argument shapes ranks are not equal");

    auto swapTranspDims = [&](VectorDims& in0, VectorDims& in1) {
        if (transposeA) {
            std::swap(in0[in0.size() - 1], in0[in0.size() - 2]);
        }
        if (transposeB) {
            std::swap(in1[in1.size() - 1], in1[in1.size() - 2]);
        }
    };

    auto inDims0 = in0.getDims();
    auto inDims1 = in1.getDims();
    auto outDims = out.getDims();

    auto minDims0 = in0.getMinDims();
    auto maxDims0 = in0.getMaxDims();
    auto minDims1 = in1.getMinDims();
    auto maxDims1 = in1.getMaxDims();

    swapTranspDims(inDims0, inDims1);
    swapTranspDims(minDims0, minDims1);
    swapTranspDims(maxDims0, maxDims1);

    auto fillDummy = [&](size_t idx0, size_t idx1) {
        if (inDims0[idx0] == Shape::UNDEFINED_DIM && inDims1[idx1] == Shape::UNDEFINED_DIM) {
            inDims0[idx0] = inDims1[idx1] = std::min(std::min(maxDims0[idx0], maxDims1[idx1]),
                                                     std::max(std::max(minDims0[idx0], minDims1[idx1]),
                                                              static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)));
        } else {
            if (inDims0[idx0] == Shape::UNDEFINED_DIM && inDims1[idx1] != Shape::UNDEFINED_DIM) {
                if (inDims1[idx1] == 1 && minDims0[idx0] != Shape::UNDEFINED_DIM) {
                    inDims0[idx0] = std::max<Dim>(minDims0[idx0], 1);
                } else {
                    inDims0[idx0] = inDims1[idx1];
                }
            } else if (inDims0[idx0] != Shape::UNDEFINED_DIM && inDims1[idx1] == Shape::UNDEFINED_DIM) {
                if (inDims0[idx0] == 1 && minDims1[idx1] != Shape::UNDEFINED_DIM) {
                    inDims1[idx1] = std::max<Dim>(minDims1[idx1], 1);
                } else {
                    inDims1[idx1] = inDims0[idx0];
                }
            }
        }
    };

    // fill k
    fillDummy(inDims0.size() - 1, inDims1.size() - 2);

    // fill m, n
    if (outDims[outDims.size() - 2] != Shape::UNDEFINED_DIM) {
        inDims0[inDims0.size() - 2] = outDims[outDims.size() - 2];
    } else if (inDims0[inDims0.size() - 2] == Shape::UNDEFINED_DIM) {
        inDims0[inDims0.size() - 2] =
            std::min(maxDims0[inDims0.size() - 2],
                     std::max(minDims0[inDims0.size() - 2], static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)));
    }

    if (outDims[outDims.size() - 1] != Shape::UNDEFINED_DIM) {
        inDims1[inDims1.size() - 1] = outDims[outDims.size() - 1];
    } else if (inDims1[inDims1.size() - 1] == Shape::UNDEFINED_DIM) {
        inDims1[inDims1.size() - 1] =
            std::min(maxDims1[inDims1.size() - 1],
                     std::max(minDims1[inDims1.size() - 1], static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)));
    }

    // fill batches with dims within each input's range that keep its broadcast pattern: a static dim stays as it is,
    // and a dynamic dim takes the output dim (or, when two dynamic dims have no common size, a dummy size within their
    // ranges), or 1 when that size is beyond its range but 1 is within it (it broadcasts); fillDummy picks the rest
    for (size_t i = 0; i < inDims0.size() - 2; i++) {
        const bool dynamic0 = inDims0[i] == Shape::UNDEFINED_DIM;
        const bool dynamic1 = inDims1[i] == Shape::UNDEFINED_DIM;
        const bool disjoint = dynamic0 && dynamic1 &&
                              std::max(minDims0[i], minDims1[i]) > std::min(maxDims0[i], maxDims1[i]) &&
                              std::min(minDims0[i], minDims1[i]) <= 1;
        if (disjoint || outDims[i] != Shape::UNDEFINED_DIM) {
            const Dim target =
                disjoint
                    ? std::min(
                          std::max(maxDims0[i], maxDims1[i]),
                          std::max({minDims0[i], minDims1[i], static_cast<Dim>(MemoryDescUtils::DEFAULT_DUMMY_VAL)}))
                    : outDims[i];
            auto fit = [&](Dim mn, Dim mx) {
                return target > mx && mn <= 1 ? Dim{1} : target;
            };
            if (dynamic0) {
                inDims0[i] = fit(minDims0[i], maxDims0[i]);
            }
            if (dynamic1) {
                inDims1[i] = fit(minDims1[i], maxDims1[i]);
            }
        } else {
            fillDummy(i, i);
        }
    }

    swapTranspDims(inDims0, inDims1);

    return {inDims0, inDims1};
}

static VectorDims makeDummyOutputDims(const VectorDims& inShape0,
                                      const VectorDims& inShape1,
                                      bool transposeA,
                                      bool transposeB,
                                      const size_t outRank) {
    VectorDims outputShape(outRank, 1);
    const size_t inRank0 = inShape0.size();
    const size_t inRank1 = inShape1.size();
    // fill m, n
    outputShape[outRank - 2] = transposeA ? inShape0[inRank0 - 1] : inShape0[inRank0 - 2];
    outputShape[outRank - 1] = transposeB ? inShape1[inRank1 - 2] : inShape1[inRank1 - 1];

    for (size_t i = 0; i < outRank - 2; i++) {
        outputShape[i] = std::max(inShape0[i], inShape1[i]);
    }

    return outputShape;
}

bool DnnlMatMulPrimitive::useWeightsDecompressionImpl(const ov::element::Type inputType,
                                                      const ov::element::Type weightsType) {
#if defined(OPENVINO_ARCH_X86_64)
    if (!dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx2)) {
        return false;
    }
#endif

#if defined(OPENVINO_ARCH_X86_64)
    // bf16/f16 x fp8: copy-B upconverts the weights to xf16, then a plain xf16 GEMM runs.
    if (any_of(weightsType, f8e4m3, f8e5m2)) {
        return hasFp8WeightsDecompressionSupport(inputType);
    }
#endif

    return (any_of(inputType, f32, bf16, f16) && any_of(weightsType, u8, i8, u4, i4));
}

DnnlShapeAgnosticDataPtr DnnlMatMulPrimitive::createShapeAgnosticData(const FCAttrs& fcAttrs,
                                                                      const MemoryArgs& memory,
                                                                      const ExecutorContext::CPtr& context,
                                                                      const bool cacheWeights) {
    MatMulAttrs attrs;
    attrs.postOps = fcAttrs.postOps;
    attrs.weightsNonTransposed = fcAttrs.weightsNonTransposed;

    return createShapeAgnosticData(attrs, memory, context, cacheWeights);
}

DnnlShapeAgnosticDataPtr DnnlMatMulPrimitive::createShapeAgnosticData(const MatMulAttrs& attrs,
                                                                      const MemoryArgs& memory,
                                                                      const ExecutorContext::CPtr& context,
                                                                      const bool cacheWeights) {
    DEBUG_LOG("Creating shape agnostic data");
    auto srcDesc = memory.at(ARG_SRC)->getDescPtr();
    auto weiDesc = memory.at(ARG_WEI)->getDescPtr();
    auto dstDesc = memory.at(ARG_DST)->getDescPtr();
    const auto& biasDesc = memory.at(ARG_BIAS)->getDescPtr();

    const auto useWeightsDecompression = useWeightsDecompressionImpl(srcDesc->getPrecision(), weiDesc->getPrecision());
    const auto postOpData =
        createPrimitiveAttrs(attrs, memory, context, useWeightsDecompression, attrs.weightsNonTransposed);

    if (srcDesc->getShape().isDynamic() || weiDesc->getShape().isDynamic()) {
        if (attrs.fcSemantic && srcDesc->getShape().getRank() != weiDesc->getShape().getRank()) {
            // FC semantic: rank-2 static weights with possibly higher-rank dynamic src/dst, so
            // only src/dst get dummy dims; K == IC and N == OC are taken from the [OC, IC] weights.
            const auto& weiDims = weiDesc->getShape().getStaticDims();
            auto srcDummyDims = MemoryDescUtils::makeDummyShape(srcDesc->getShape()).getStaticDims();
            srcDummyDims.back() = weiDims[weiDims.size() - 1];
            auto dstDummyDims = srcDummyDims;
            dstDummyDims.back() = weiDims[weiDims.size() - 2];

            srcDesc = std::make_shared<DnnlBlockedMemoryDesc>(srcDesc->getPrecision(), Shape(srcDummyDims));
            dstDesc = std::make_shared<DnnlBlockedMemoryDesc>(dstDesc->getPrecision(), Shape(dstDummyDims));
        } else {
            const auto& srcShape = srcDesc->getShape();
            const auto& weiShape = weiDesc->getShape();
            auto [inDymmyDims, weiDymmyDims] =
                makeDummyInputDims(srcShape, weiShape, dstDesc->getShape(), attrs.transposeA, attrs.transposeB);
            const auto& outDymmyDims = makeDummyOutputDims(inDymmyDims,
                                                           weiDymmyDims,
                                                           attrs.transposeA,
                                                           attrs.transposeB,
                                                           dstDesc->getShape().getRank());
            srcDesc = std::make_shared<DnnlBlockedMemoryDesc>(srcDesc->getPrecision(), Shape(inDymmyDims));
            weiDesc = std::make_shared<DnnlBlockedMemoryDesc>(weiDesc->getPrecision(), Shape(weiDymmyDims));
            dstDesc = std::make_shared<DnnlBlockedMemoryDesc>(dstDesc->getPrecision(), Shape(outDymmyDims));
        }
    }

    dnnl::memory::desc srcDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(srcDesc)->getDnnlDesc();
    dnnl::memory::desc weiDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiDesc)->getDnnlDesc();
    dnnl::memory::desc dstDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(dstDesc)->getDnnlDesc();
    const dnnl::memory::desc biaDnnlDesc = MemoryDescUtils::convertToDnnlMemoryDesc(biasDesc)->getDnnlDesc();
    // Folded here as in create(), so that the implementation type chosen on these descriptors is the one create()
    // looks for.
    const auto fold = foldBatchDims(attrs, postOpData.attr, srcDnnlDesc, weiDnnlDesc, dstDnnlDesc, biaDnnlDesc);
    if (fold) {
        srcDnnlDesc = fold->src;
        weiDnnlDesc = fold->wei;
        dstDnnlDesc = fold->dst;
    }

    const auto primDesc = createPrimitiveDesc(srcDnnlDesc,
                                              weiDnnlDesc,
                                              biaDnnlDesc,
                                              dstDnnlDesc,
                                              postOpData.attr,
                                              context->getEngine(),
                                              context->getImplPriorities(),
                                              impl_desc_type::undef,
                                              attrs.transposeA,
                                              attrs.transposeB,
                                              false,
                                              useWeightsDecompression,
                                              attrs.fcSemantic);

    if (attrs.constantWeights && cacheWeights) {
        const auto weightsDesc = DnnlExtensionUtils::makeDescriptor(primDesc.weights_desc());
        auto originalWeightsDesc = MemoryDescUtils::convertToDnnlMemoryDesc(weiDesc);

        if (attrs.fcSemantic) {
            originalWeightsDesc = makeTransposedWeightDescriptor(originalWeightsDesc, weightsDesc, attrs);
        }

        // ignore the result since we just need to put the packed weights into the cache
        (void)utils::prepareWeightsMemory(originalWeightsDesc, weightsDesc, memory.at(ARG_WEI), context);
    }

    const auto defaultImpType = parse_impl_name(primDesc.impl_info_str());

    auto shapeAgnosticData = std::make_shared<DnnlShapeAgnosticData>(postOpData, defaultImpType);
    shapeAgnosticData->m_batchFolded = fold.has_value();
    return shapeAgnosticData;
}

static impl_desc_type implTypeFromPrimDesc(const dnnl::primitive_desc& primDesc) {
    const auto implType = parse_impl_name(primDesc.impl_info_str());
    if (implType == ov::intel_cpu::brgemm_avx512_amx &&
        primDesc.weights_desc().get_format_kind() == memory::format_kind::sparse) {
        return ov::intel_cpu::brgemm_sparse_avx512_amx;
    }

    return implType;
}

// The same [B, M, K] src, column-major in M and K.
static dnnl::memory::desc makeColMajorSrcDesc(const dnnl::memory::desc& src) {
    const auto dims = src.get_dims();
    const auto m = dims[1];
    const auto k = dims[2];
    return {dims, src.get_data_type(), memory::dims{m * k, 1, m}};
}

dnnl::primitive_desc DnnlMatMulPrimitive::createPrimitiveDescForKey(const Key& key,
                                                                    const dnnl::engine& engine,
                                                                    const std::vector<impl_desc_type>& implPriorities,
                                                                    const impl_desc_type defaultImplType) {
    const auto useWeightsDecompression = useWeightsDecompressionImpl(key.src->getPrecision(), key.wei->getPrecision());
    auto create = [&](const dnnl::memory::desc& src) {
        return ov::intel_cpu::createPrimitiveDesc(src,
                                                  key.wei->getDnnlDesc(),
                                                  key.bias->getDnnlDesc(),
                                                  key.dst->getDnnlDesc(),
                                                  key.attr,
                                                  engine,
                                                  implPriorities,
                                                  defaultImplType,
                                                  key.transposeA,
                                                  key.transposeB,
                                                  false,
                                                  useWeightsDecompression,
                                                  key.fcSemantic);
    };
    if (key.colMajorSrc) {
        // only worth the copy of src when ACL runs it, which then computes (B * A)^T; otherwise the row-major
        // problem gets the implementation chosen for it
        auto primDesc = create(makeColMajorSrcDesc(key.src->getDnnlDesc()));
        if (primDesc && implTypeFromPrimDesc(primDesc) == impl_desc_type::gemm_acl) {
            return primDesc;
        }
    }
    return create(key.src->getDnnlDesc());
}

DnnlMatMulPrimitive::DnnlMatMulPrimitive(const Key& key,
                                         const dnnl::engine& engine,
                                         const std::shared_ptr<ThreadPool>& threadPool,
                                         const std::vector<impl_desc_type>& implPriorities,
                                         const impl_desc_type defaultImplType)
    : m_stream(make_stream(engine, threadPool)),
      m_primDesc(createPrimitiveDescForKey(key, engine, implPriorities, defaultImplType)),
      m_implType(implTypeFromPrimDesc(m_primDesc)),
      m_srcDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.src_desc())),
      m_weiDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.weights_desc())),
      m_dstDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.dst_desc())),
      m_scratchPadDesc(DnnlExtensionUtils::makeDescriptor(m_primDesc.scratchpad_desc())),
      m_prim(primitive(m_primDesc)) {
    if (!key.colMajorSrc || m_primDesc.src_desc() == key.src->getDnnlDesc()) {
        return;
    }
    // The primitive reads a column-major copy of src. Callers still bind src as it is, and the copy is written to
    // the scratchpad, after the primitive's own part (the scratchpad, unlike the primitive, is not shared).
    constexpr size_t scratchpadAlignment = 64;
    m_colMajorSrcDesc = m_primDesc.src_desc();
    m_srcDesc = DnnlExtensionUtils::makeDescriptor(key.src->getDnnlDesc());
    const auto scratchpadSize = m_primDesc.scratchpad_desc().get_size();
    m_colMajorSrcOffset = (scratchpadSize + scratchpadAlignment - 1) / scratchpadAlignment * scratchpadAlignment;
    const auto totalSize =
        static_cast<memory::dim>(m_colMajorSrcOffset) + static_cast<memory::dim>(m_colMajorSrcDesc.get_size());
    m_scratchPadDesc = DnnlExtensionUtils::makeDescriptor(
        dnnl::memory::desc({totalSize}, memory::data_type::u8, memory::format_tag::a));
    m_srcReorder =
        dnnl::reorder(dnnl::reorder::primitive_desc(engine, key.src->getDnnlDesc(), engine, m_colMajorSrcDesc));
}

void DnnlMatMulPrimitive::execute(const dnnl_primitive_args& primArgs) const {
    if (!m_srcReorder) {
        m_prim.execute(m_stream, primArgs);
        return;
    }
    // copy src to its column-major form in the scratchpad, then run the primitive on the copy
    auto* const scratchpad = static_cast<uint8_t*>(primArgs.at(DNNL_ARG_SCRATCHPAD).get_data_handle());
    const dnnl::memory colMajorSrc(m_colMajorSrcDesc, m_stream.get_engine(), scratchpad + m_colMajorSrcOffset);
    m_srcReorder.execute(m_stream, {{DNNL_ARG_FROM, primArgs.at(DNNL_ARG_SRC)}, {DNNL_ARG_TO, colMajorSrc}});
    auto args = primArgs;
    args[DNNL_ARG_SRC] = colMajorSrc;
    m_prim.execute(m_stream, args);
}

}  // namespace ov::intel_cpu
