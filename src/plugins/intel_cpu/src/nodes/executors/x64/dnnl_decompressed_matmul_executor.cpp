// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_decompressed_matmul_executor.hpp"

#include <oneapi/dnnl/dnnl_types.h>

#include <algorithm>
#include <common/primitive_attr.hpp>
#include <common/primitive_hashing.hpp>
#include <common/utils.hpp>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <oneapi/dnnl/dnnl_threadpool.hpp>
#include <oneapi/dnnl/dnnl_threadpool_iface.hpp>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu_memory.h"
#include "cpu_shape.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "dnnl_postops_composer.h"
#include "memory_desc/cpu_blocked_memory_desc.h"
#include "nodes/common/cpu_convert.h"
#include "nodes/executors/debug_messages.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/fullyconnected_config.hpp"
#include "nodes/executors/implementation_utils.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "nodes/kernels/x64/weight_decompression/weight_decompression_kernel.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "post_ops.hpp"
#include "thread_pool_imp.hpp"

namespace ov::intel_cpu {

namespace {

class SingleThreadPool final : public dnnl::threadpool_interop::threadpool_iface {
public:
    [[nodiscard]] int get_num_threads() const override {
        return 1;
    }
    [[nodiscard]] bool get_in_parallel() const override {
        return true;
    }
    [[nodiscard]] uint64_t get_flags() const override {
        return 0;
    }
    void parallel_for(int n, const std::function<void(int, int)>& fn) override {
        for (int i = 0; i < n; ++i) {
            fn(i, n);
        }
    }
    void wait() override {}
};

dnnl::stream makeSingleThreadStream(const dnnl::engine& engine, dnnl::threadpool_interop::threadpool_iface& tp) {
#if OV_THREAD == OV_THREAD_TBB_ADAPTIVE
    return dnnl::threadpool_interop::make_stream(engine, &tp);
#else
    (void)tp;
    return dnnl::stream(engine);
#endif
}

inline size_t alignUp(size_t val, size_t alignment) {
    return (val + alignment - 1) / alignment * alignment;
}

bool hasOnlyActivationPostOps(const PostOps& postOps) {
    return std::ranges::all_of(postOps, [](const auto& op) {
        return op.type() == typeid(ActivationPostOp);
    });
}

struct DecompKernelKey {
    WeightDecompConfig cfg;

    [[nodiscard]] size_t hash() const {
        using namespace dnnl::impl;
        size_t seed = 0;
        seed = hash_combine(seed, static_cast<size_t>(static_cast<ov::element::Type_t>(cfg.wei_prc)));
        seed = hash_combine(seed, static_cast<size_t>(static_cast<ov::element::Type_t>(cfg.dst_prc)));
        seed = hash_combine(seed, static_cast<size_t>(static_cast<ov::element::Type_t>(cfg.scale_prc)));
        seed = hash_combine(seed, static_cast<size_t>(static_cast<ov::element::Type_t>(cfg.zp_prc)));
        seed = hash_combine(seed, static_cast<size_t>(cfg.with_scales));
        seed = hash_combine(seed, static_cast<size_t>(cfg.is_scalar_scale));
        seed = hash_combine(seed, static_cast<size_t>(cfg.with_zp));
        seed = hash_combine(seed, static_cast<size_t>(cfg.is_scalar_zp));
        return seed;
    }

    bool operator==(const DecompKernelKey& rhs) const {
        return cfg.wei_prc == rhs.cfg.wei_prc && cfg.dst_prc == rhs.cfg.dst_prc && cfg.scale_prc == rhs.cfg.scale_prc &&
               cfg.zp_prc == rhs.cfg.zp_prc && cfg.with_scales == rhs.cfg.with_scales &&
               cfg.is_scalar_scale == rhs.cfg.is_scalar_scale && cfg.with_zp == rhs.cfg.with_zp &&
               cfg.is_scalar_zp == rhs.cfg.is_scalar_zp;
    }
};

struct MatMulKey {
    dnnl::memory::desc srcMd;
    dnnl::memory::desc weiMd;
    dnnl::memory::desc biasMd;
    dnnl::memory::desc dstMd;
    dnnl::primitive_attr attr;

    [[nodiscard]] size_t hash() const {
        using namespace dnnl::impl;
        using namespace dnnl::impl::primitive_hashing;

        size_t seed = 0;
        for (const auto& md : {srcMd, weiMd, biasMd, dstMd}) {
            if (md) {
                seed = hash_combine(seed, get_md_hash(*md.get()));
            }
        }
        seed = hash_combine(seed, get_attr_hash(*attr.get()));
        return seed;
    }

    bool operator==(const MatMulKey& rhs) const {
        return srcMd == rhs.srcMd && weiMd == rhs.weiMd && biasMd == rhs.biasMd && dstMd == rhs.dstMd &&
               *attr.get() == *rhs.attr.get();
    }
};

struct CachedMatMul {
    dnnl::matmul::primitive_desc pd;
    dnnl::matmul prim;
};

struct PostOpsKey {
    dnnl::memory::desc dstMd;
    dnnl::primitive_attr attr;

    [[nodiscard]] size_t hash() const {
        using namespace dnnl::impl;
        using namespace dnnl::impl::primitive_hashing;

        size_t seed = 0;
        if (dstMd) {
            seed = hash_combine(seed, get_md_hash(*dstMd.get()));
        }
        seed = hash_combine(seed, get_attr_hash(*attr.get()));
        return seed;
    }

    bool operator==(const PostOpsKey& rhs) const {
        return dstMd == rhs.dstMd && *attr.get() == *rhs.attr.get();
    }
};

}  // namespace

bool DnnlDecompressedMatMulExecutor::supports(const FCConfig& config) {
    VERIFY(!config.attrs.sparseWeights, UNSUPPORTED_SPARSE_WEIGHTS);
    VERIFY(weiRank(config) == 2U, UNSUPPORTED_WEI_RANK);
    VERIFY(WeightDecompressionKernel::supports(weiType(config), srcType(config)), UNSUPPORTED_SRC_WEI_PRECISIONS);
    return true;
}

DnnlDecompressedMatMulExecutor::DnnlDecompressedMatMulExecutor(FCAttrs attrs,
                                                               const MemoryArgs& memory,
                                                               ExecutorContext::CPtr context)
    : m_attrs(std::move(attrs)),
      m_context(std::move(context)),
      m_singleTp(std::make_unique<SingleThreadPool>()),
      m_stream(make_stream(m_context->getEngine(), m_context->getThreadPool())) {
    const size_t maxThreads = static_cast<size_t>(std::max(1, parallel_get_max_threads()));
    m_singleStreams.reserve(maxThreads);
    for (size_t i = 0; i < maxThreads; ++i) {
        m_singleStreams.push_back(makeSingleThreadStream(m_context->getEngine(), *m_singleTp));
    }
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& weiMem = memory.at(ARG_WEI);
    const auto& dstMem = memory.at(ARG_DST);
    const auto& biasMem = memory.at(ARG_BIAS);

    m_srcPrc = srcMem->getPrecision();
    m_weiPrc = weiMem->getPrecision();
    m_dstPrc = dstMem->getPrecision();
    m_hasBias = !biasMem->getDesc().empty();
    if (m_hasBias) {
        m_biasPrc = biasMem->getPrecision();
        m_isScalarBias = biasMem->getShape().getElementsCount() == 1;
    }

    const auto& weiDims = weiMem->getShape().getStaticDims();
    OPENVINO_ASSERT(weiDims.size() == 2U, "DnnlDecompressedMatMulExecutor expects 2D weights [OC, IC]");
    m_OC = weiDims[0];
    m_IC = weiDims[1];

    // Inspect scale/zero-point presence first so we can instantiate the codec kernel
    // and query its alignment/row-byte geometry before tiling.
    const auto scaleIt = memory.find(ARG_WEI | ARG_ATTR_SCALES);
    const bool hasScaleMem = (scaleIt != memory.end()) && scaleIt->second && !scaleIt->second->getDesc().empty();
    const bool scalarScale = hasScaleMem && scaleIt->second->getShape().getElementsCount() == 1;

    const auto zpIt = memory.find(ARG_WEI | ARG_ATTR_ZERO_POINTS);
    const bool hasZpMem = (zpIt != memory.end()) && zpIt->second && !zpIt->second->getDesc().empty();
    const bool scalarZp = hasZpMem && zpIt->second->getShape().getElementsCount() == 1;

    WeightDecompConfig cfg;
    cfg.wei_prc = m_weiPrc;
    cfg.dst_prc = m_srcPrc;
    cfg.scale_prc = ov::element::f32;
    cfg.zp_prc = ov::element::f32;
    cfg.with_scales = hasScaleMem;
    cfg.is_scalar_scale = scalarScale;
    cfg.with_zp = hasZpMem;
    cfg.is_scalar_zp = scalarZp;
    if (const auto runtimeCache = m_context->getRuntimeCache()) {
        m_decompKernel = runtimeCache
                             ->getOrCreate(DecompKernelKey{cfg},
                                           [](const DecompKernelKey& k) {
                                               return WeightDecompressionKernel::create(k.cfg);
                                           })
                             .first;
    } else {
        m_decompKernel = WeightDecompressionKernel::create(cfg);
    }
    m_nAlignment = m_decompKernel->nAlignment();

    // Pick N tile size (multiple of nAlignment) so one decompressed B tile [IC, N_blk] fits in L2 cache (~512 KB)
    const size_t elemSize = m_srcPrc == ov::element::bf16 ? sizeof(uint16_t) : sizeof(float);
    constexpr size_t kL2TileBudget = 512UL * 1024UL;
    const size_t maxBlk = std::max<size_t>(m_nAlignment, alignUp(64, m_nAlignment));
    const size_t midBlk = std::max<size_t>(m_nAlignment, alignUp(32, m_nAlignment));
    if (maxBlk * m_IC * elemSize <= kL2TileBudget) {
        m_N_blk = maxBlk;
    } else if (midBlk * m_IC * elemSize <= kL2TileBudget) {
        m_N_blk = midBlk;
    } else {
        m_N_blk = m_nAlignment;
    }
    if (m_OC < m_N_blk) {
        m_N_blk = alignUp(m_OC, m_nAlignment);
    }

    // Build tile descriptors using kernel-provided rowBytes()
    size_t weiOffset = 0;
    for (size_t n0 = 0; n0 < m_OC; n0 += m_N_blk) {
        const size_t nb = std::min(m_N_blk, m_OC - n0);
        const size_t nbStride = alignUp(nb, m_nAlignment);
        TileInfo tile;
        tile.n0 = n0;
        tile.nb = nb;
        tile.nb_stride = nbStride;
        tile.wei_offset = weiOffset;
        weiOffset += m_IC * m_decompKernel->rowBytes(nbStride);
        m_tiles.push_back(tile);
    }
    m_hasTail = !m_tiles.empty() && (m_tiles.back().nb != m_N_blk);

    prepackWeights(memory);
    prepackScalesAndZp(memory);

    m_fusePostOpsInMatMul = hasOnlyActivationPostOps(m_attrs.postOps);

    if (!srcMem->getDesc().getShape().isDynamic()) {
        update(memory);
    } else {
        createMatMulPrimitives(1, memory);
        m_curM = 0;
    }
}

void DnnlDecompressedMatMulExecutor::prepackWeights(const MemoryArgs& memory) {
    const size_t totalBytes =
        m_tiles.empty() ? 0 : (m_tiles.back().wei_offset + m_IC * m_decompKernel->rowBytes(m_tiles.back().nb_stride));
    if (totalBytes == 0) {
        m_packedWei.reset();
        return;
    }

    const auto& weiMem = memory.at(ARG_WEI);
    const bool nonTransposed = m_attrs.weightsNonTransposed;

    auto create = [&]() {
        const auto* srcData = weiMem->getDataAs<const uint8_t>();
        auto mem =
            std::make_shared<Memory>(m_context->getEngine(), CpuBlockedMemoryDesc(ov::element::u8, Shape{totalBytes}));
        auto* dstData = mem->getDataAs<uint8_t>();
        std::memset(dstData, 0, totalBytes);

        parallel_for(m_tiles.size(), [&](size_t t) {
            const auto& tile = m_tiles[t];
            m_decompKernel->packTile(srcData,
                                     dstData + tile.wei_offset,
                                     m_OC,
                                     m_IC,
                                     tile.n0,
                                     tile.nb,
                                     tile.nb_stride,
                                     nonTransposed);
        });
        return mem;
    };

    if (const auto weightCache = m_context->getWeightsCache()) {
        const std::string key =
            "dnnl_decompressed_matmul_" + m_weiPrc.get_type_name() + "_" + m_srcPrc.get_type_name() + "_" +
            std::to_string(m_OC) + "_" + std::to_string(m_IC) + "_" + std::to_string(m_N_blk) + "_" +
            std::to_string(m_nAlignment) + "_" + std::to_string(static_cast<int>(nonTransposed)) + "_" +
            std::to_string(weiMem->getSize()) + "_" + std::to_string(reinterpret_cast<uintptr_t>(weiMem->getData()));
        m_packedWei = MemoryPtr(*weightCache->findOrCreate(key, create));
    } else {
        m_packedWei = create();
    }
}

void DnnlDecompressedMatMulExecutor::prepackScalesAndZp(const MemoryArgs& memory) {
    const bool nonTransposed = m_attrs.weightsNonTransposed;

    auto convertAndPackParam = [&](const MemoryCPtr& paramMem,
                                   bool& enabled,
                                   bool& isScalar,
                                   size_t& numGroups,
                                   std::vector<float>& packedBuf,
                                   size_t TileInfo::*offsetField) {
        if (!paramMem || paramMem->getDesc().empty()) {
            enabled = false;
            isScalar = false;
            numGroups = 1;
            return;
        }

        const auto& dims = paramMem->getShape().getStaticDims();
        const size_t totalElems = paramMem->getShape().getElementsCount();
        std::vector<float> tmpF32(totalElems, 0.0F);
        cpu_convert(paramMem->getData(), tmpF32.data(), paramMem->getPrecision(), ov::element::f32, totalElems);

        enabled = true;
        if (totalElems == 1) {
            isScalar = true;
            numGroups = 1;
            packedBuf = {tmpF32[0]};
            return;
        }

        isScalar = false;
        size_t G = 1;
        if (dims.size() == 1) {
            OPENVINO_ASSERT(dims[0] == m_OC, "Unexpected 1D decompression param size: ", dims[0]);
            G = 1;
        } else {
            const size_t d0 = dims[dims.size() - 2];
            const size_t d1 = dims[dims.size() - 1];
            OPENVINO_ASSERT(d0 == m_OC, "Unexpected decompression param OC dim: ", d0, " vs ", m_OC);
            G = d1;
        }
        OPENVINO_ASSERT(m_IC % G == 0, "IC (", m_IC, ") must be divisible by groups (", G, ")");
        numGroups = G;

        size_t offset = 0;
        for (auto& tile : m_tiles) {
            tile.*offsetField = offset;
            offset += G * tile.nb_stride;
        }
        packedBuf.assign(offset, 0.0F);

        for (const auto& tile : m_tiles) {
            float* dstTile = packedBuf.data() + tile.*offsetField;
            for (size_t g = 0; g < G; ++g) {
                float* dstRow = dstTile + g * tile.nb_stride;
                for (size_t j = 0; j < tile.nb; ++j) {
                    const size_t oc = tile.n0 + j;
                    const size_t srcIdx = nonTransposed ? (g * m_OC + oc) : (oc * G + g);
                    dstRow[j] = tmpF32[srcIdx];
                }
            }
        }
    };

    if (auto it = memory.find(ARG_WEI | ARG_ATTR_SCALES); it != memory.end()) {
        convertAndPackParam(it->second,
                            m_withScales,
                            m_isScalarScale,
                            m_scaleGroups,
                            m_packedScales,
                            &TileInfo::scale_offset);
    }

    if (auto it = memory.find(ARG_WEI | ARG_ATTR_ZERO_POINTS); it != memory.end()) {
        convertAndPackParam(it->second, m_withZp, m_isScalarZp, m_zpGroups, m_packedZp, &TileInfo::zp_offset);
    }

    m_numGroups = std::max(m_scaleGroups, m_zpGroups);
    OPENVINO_ASSERT(m_IC % m_numGroups == 0, "IC must be divisible by decompression groups");
    m_groupSize = m_IC / m_numGroups;
}

void DnnlDecompressedMatMulExecutor::createMatMulPrimitives(size_t M, const MemoryArgs& memory) {
    const auto& engine = m_context->getEngine();
    const auto srcDt = DnnlExtensionUtils::ElementTypeToDataType(m_srcPrc);
    const auto dstDt = DnnlExtensionUtils::ElementTypeToDataType(m_dstPrc);
    const auto biasDt =
        m_hasBias ? DnnlExtensionUtils::ElementTypeToDataType(m_biasPrc) : dnnl::memory::data_type::undef;

    auto getOrCreateMatMul = [&](size_t nb, size_t nbStride) {
        const dnnl::memory::dims srcDims{static_cast<dnnl::memory::dim>(M), static_cast<dnnl::memory::dim>(m_IC)};
        const dnnl::memory::dims weiDims{static_cast<dnnl::memory::dim>(m_IC), static_cast<dnnl::memory::dim>(nb)};
        const dnnl::memory::dims weiStrides{static_cast<dnnl::memory::dim>(nbStride), 1};
        const dnnl::memory::dims dstDims{static_cast<dnnl::memory::dim>(M), static_cast<dnnl::memory::dim>(nb)};
        const dnnl::memory::dims dstStrides{static_cast<dnnl::memory::dim>(m_OC), 1};

        const dnnl::memory::desc srcMd(srcDims, srcDt, dnnl::memory::format_tag::ab);
        const dnnl::memory::desc weiMd(weiDims, srcDt, weiStrides);
        const dnnl::memory::desc dstMd(dstDims, dstDt, dstStrides);

        dnnl::memory::desc biasMd;
        if (m_hasBias) {
            const dnnl::memory::dims biasDims{1, static_cast<dnnl::memory::dim>(m_isScalarBias ? 1 : nb)};
            biasMd = dnnl::memory::desc(biasDims, biasDt, dnnl::memory::format_tag::ab);
        }

        dnnl::primitive_attr attr;
        if (m_fusePostOpsInMatMul && !m_attrs.postOps.empty()) {
            const VectorDims tileDstDims{M, nb};
            DnnlPostOpsComposer
                dnnlpoc(m_attrs.postOps, engine, tileDstDims, 1, false, 1 << 0, memory, dstDt, m_attrs.dqScales);
            auto composed = dnnlpoc.compose();
            attr = composed.attr;
        }
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        const MatMulKey key{srcMd, weiMd, biasMd, dstMd, attr};
        auto builder = [&engine](const MatMulKey& k) {
            auto pd = k.biasMd ? dnnl::matmul::primitive_desc(engine, k.srcMd, k.weiMd, k.biasMd, k.dstMd, k.attr)
                               : dnnl::matmul::primitive_desc(engine, k.srcMd, k.weiMd, k.dstMd, k.attr);
            auto prim = dnnl::matmul(pd);
            return std::make_shared<CachedMatMul>(CachedMatMul{std::move(pd), std::move(prim)});
        };

        if (const auto runtimeCache = m_context->getRuntimeCache()) {
            return runtimeCache->getOrCreate(key, builder).first;
        }
        return builder(key);
    };

    const bool hasFullTile = !m_tiles.empty() && m_tiles.front().nb == m_N_blk;
    if (hasFullTile) {
        const auto cached = getOrCreateMatMul(m_N_blk, m_N_blk);
        m_bodyPd = cached->pd;
        m_bodyPrim = cached->prim;
        m_implType = parse_impl_name(m_bodyPd.impl_info_str());
    }
    if (m_hasTail) {
        const auto& tail = m_tiles.back();
        const auto cached = getOrCreateMatMul(tail.nb, tail.nb_stride);
        m_tailPd = cached->pd;
        m_tailPrim = cached->prim;
        if (!hasFullTile) {
            m_implType = parse_impl_name(m_tailPd.impl_info_str());
        }
    }

    const size_t elemSize = m_srcPrc == ov::element::bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t maxNbStride = m_tiles.empty() ? 0 : m_tiles.front().nb_stride;
    m_bTileBytesAligned = alignUp(m_IC * maxNbStride * elemSize, 64);

    size_t maxDnnlScratch = 0;
    if (hasFullTile) {
        maxDnnlScratch = std::max(maxDnnlScratch, m_bodyPd.scratchpad_desc().get_size());
    }
    if (m_hasTail) {
        maxDnnlScratch = std::max(maxDnnlScratch, m_tailPd.scratchpad_desc().get_size());
    }
    m_dnnlScratchBytesAligned = alignUp(maxDnnlScratch, 64);

    const size_t nthr = static_cast<size_t>(std::max(1, parallel_get_max_threads()));
    const size_t requiredScratch = nthr * (m_bTileBytesAligned + m_dnnlScratchBytesAligned);
    if (requiredScratch > 0 && (!m_threadScratch || requiredScratch > m_threadScratchBytes)) {
        const auto scratchDesc = std::make_shared<CpuBlockedMemoryDesc>(ov::element::u8, Shape{requiredScratch});
        m_threadScratch = m_context->getScratchPad()->createScratchPadMem(scratchDesc);
        m_threadScratchBytes = requiredScratch;
    }
}

void DnnlDecompressedMatMulExecutor::createPostOpsPrimitive(size_t M, const MemoryArgs& memory) {
    const auto& engine = m_context->getEngine();
    const auto dstDt = DnnlExtensionUtils::ElementTypeToDataType(m_dstPrc);
    const VectorDims dstDims{M, m_OC};

    DnnlPostOpsComposer dnnlpoc(m_attrs.postOps, engine, dstDims, 1, false, 1 << 0, memory, dstDt, m_attrs.dqScales);
    m_postOpsData = dnnlpoc.compose();

    const dnnl::memory::desc dstMd({static_cast<dnnl::memory::dim>(M), static_cast<dnnl::memory::dim>(m_OC)},
                                   dstDt,
                                   dnnl::memory::format_tag::ab);
    const PostOpsKey key{dstMd, m_postOpsData->attr};
    auto builder = [&engine](const PostOpsKey& k) {
        const dnnl::eltwise_forward::primitive_desc pd(engine,
                                                       dnnl::prop_kind::forward_inference,
                                                       dnnl::algorithm::eltwise_linear,
                                                       k.dstMd,
                                                       k.dstMd,
                                                       1.0F,
                                                       0.0F,
                                                       k.attr);
        return std::make_shared<dnnl::eltwise_forward>(pd);
    };

    if (const auto runtimeCache = m_context->getRuntimeCache()) {
        m_postOpsPrim = *runtimeCache->getOrCreate(key, builder).first;
    } else {
        m_postOpsPrim = *builder(key);
    }
    m_postOpsArgs = m_postOpsData->dnnlArgs;
}

bool DnnlDecompressedMatMulExecutor::update(const MemoryArgs& memory) {
    const auto& srcShape = memory.at(ARG_SRC)->getShape();
    const size_t totalSrcElems = srcShape.getElementsCount();
    OPENVINO_ASSERT(totalSrcElems % m_IC == 0, "Source elements not divisible by IC");
    const size_t M = totalSrcElems / m_IC;

    if (M == 0) {
        m_curM = 0;
        return true;
    }

    if (M != m_curM) {
        createMatMulPrimitives(M, memory);
        if (!m_fusePostOpsInMatMul) {
            createPostOpsPrimitive(M, memory);
        }
        m_curM = M;
    }

    return true;
}

void DnnlDecompressedMatMulExecutor::execute(const MemoryArgs& memory) {
    if (m_curM == 0 || m_tiles.empty()) {
        return;
    }

    const auto& engine = m_context->getEngine();
    void* srcPtr = memory.at(ARG_SRC)->getData();
    auto* dstPtr = static_cast<uint8_t*>(memory.at(ARG_DST)->getData());
    auto* biasPtr = m_hasBias ? static_cast<uint8_t*>(memory.at(ARG_BIAS)->getData()) : nullptr;

    const auto* packedWeiData = m_packedWei->getDataAs<const uint8_t>();
    auto* scratchBase = m_threadScratch->getDataAs<uint8_t>();
    const size_t dstElemSize = m_dstPrc.size();
    const size_t biasElemSize = m_hasBias ? m_biasPrc.size() : 0;
    const size_t bElemSize = m_srcPrc == ov::element::bf16 ? sizeof(uint16_t) : sizeof(float);
    const size_t perThrBytes = m_bTileBytesAligned + m_dnnlScratchBytesAligned;
    const size_t numTiles = m_tiles.size();
    const int nthr = std::min(parallel_get_max_threads(), static_cast<int>(numTiles));

    parallel_nt(nthr, [&](const int ithr, const int actualNthr) {
        size_t tStart = 0;
        size_t tEnd = 0;
        splitter(numTiles, actualNthr, ithr, tStart, tEnd);
        if (tStart >= tEnd) {
            return;
        }

        auto& localStream = m_singleStreams[static_cast<size_t>(ithr)];

        uint8_t* thrBase = scratchBase + static_cast<size_t>(ithr) * perThrBytes;
        uint8_t* bTileBuf = thrBase;
        uint8_t* dnnlScratchBuf = thrBase + m_bTileBytesAligned;

        const bool hasBodyInRange = !m_hasTail || (tStart + 1 < numTiles);
        dnnl::memory bodyDstMem;
        dnnl::memory bodyBiasMem;
        std::unordered_map<int, dnnl::memory> bodyArgs;
        if (hasBodyInRange) {
            bodyArgs[DNNL_ARG_SRC] = dnnl::memory(m_bodyPd.src_desc(), engine, srcPtr);
            bodyArgs[DNNL_ARG_WEIGHTS] = dnnl::memory(m_bodyPd.weights_desc(), engine, bTileBuf);
            bodyDstMem = dnnl::memory(m_bodyPd.dst_desc(), engine, dstPtr);
            bodyArgs[DNNL_ARG_DST] = bodyDstMem;
            if (m_hasBias) {
                bodyBiasMem = dnnl::memory(m_bodyPd.bias_desc(), engine, biasPtr);
                bodyArgs[DNNL_ARG_BIAS] = bodyBiasMem;
            }
            if (m_dnnlScratchBytesAligned > 0) {
                bodyArgs[DNNL_ARG_SCRATCHPAD] = dnnl::memory(m_bodyPd.scratchpad_desc(), engine, dnnlScratchBuf);
            }
        }

        for (size_t t = tStart; t < tEnd; ++t) {
            const auto& tile = m_tiles[t];
            const bool isTail = m_hasTail && (t + 1 == numTiles);

            // 1. Decompress weight tile via WeightDecompressionKernel into L2-resident buffer
            const uint8_t* tileWei = packedWeiData + tile.wei_offset;
            const size_t weiRowBytes = m_decompKernel->rowBytes(tile.nb_stride);
            const size_t dstRowBytes = tile.nb_stride * bElemSize;
            const size_t nBlocks = tile.nb_stride / m_nAlignment;

            for (size_t g = 0; g < m_numGroups; ++g) {
                WeightDecompCallArgs args{};
                args.wei = tileWei + g * m_groupSize * weiRowBytes;
                args.dst = bTileBuf + g * m_groupSize * dstRowBytes;
                if (m_withScales) {
                    if (m_isScalarScale) {
                        args.scales = m_packedScales.data();
                    } else {
                        const size_t sg = (g * m_scaleGroups) / m_numGroups;
                        args.scales = m_packedScales.data() + tile.scale_offset + sg * tile.nb_stride;
                    }
                }
                if (m_withZp) {
                    if (m_isScalarZp) {
                        args.zero_points = m_packedZp.data();
                    } else {
                        const size_t zg = (g * m_zpGroups) / m_numGroups;
                        args.zero_points = m_packedZp.data() + tile.zp_offset + zg * tile.nb_stride;
                    }
                }
                args.k_size = m_groupSize;
                args.n_blocks = nBlocks;
                m_decompKernel->decompress(args);
            }

            // 2. Execute single-threaded oneDNN matmul on this tile
            if (isTail) {
                std::unordered_map<int, dnnl::memory> tailArgs;
                tailArgs[DNNL_ARG_SRC] = dnnl::memory(m_tailPd.src_desc(), engine, srcPtr);
                tailArgs[DNNL_ARG_WEIGHTS] = dnnl::memory(m_tailPd.weights_desc(), engine, bTileBuf);
                tailArgs[DNNL_ARG_DST] = dnnl::memory(m_tailPd.dst_desc(), engine, dstPtr + tile.n0 * dstElemSize);
                if (m_hasBias) {
                    void* tileBias = m_isScalarBias ? biasPtr : (biasPtr + tile.n0 * biasElemSize);
                    tailArgs[DNNL_ARG_BIAS] = dnnl::memory(m_tailPd.bias_desc(), engine, tileBias);
                }
                if (m_dnnlScratchBytesAligned > 0) {
                    tailArgs[DNNL_ARG_SCRATCHPAD] = dnnl::memory(m_tailPd.scratchpad_desc(), engine, dnnlScratchBuf);
                }
                m_tailPrim.execute(localStream, tailArgs);
            } else {
                bodyDstMem.set_data_handle(dstPtr + tile.n0 * dstElemSize);
                if (m_hasBias && !m_isScalarBias) {
                    bodyBiasMem.set_data_handle(biasPtr + tile.n0 * biasElemSize);
                }
                m_bodyPrim.execute(localStream, bodyArgs);
            }
        }
    });

    if (!m_fusePostOpsInMatMul) {
        const auto dstDt = DnnlExtensionUtils::ElementTypeToDataType(m_dstPrc);
        const dnnl::memory::desc dstMd({static_cast<dnnl::memory::dim>(m_curM), static_cast<dnnl::memory::dim>(m_OC)},
                                       dstDt,
                                       dnnl::memory::format_tag::ab);
        dnnl::memory dstMem(dstMd, engine, dstPtr);
        m_postOpsArgs[DNNL_ARG_SRC] = dstMem;
        m_postOpsArgs[DNNL_ARG_DST] = dstMem;
        m_postOpsPrim.execute(m_stream, m_postOpsArgs);
    }
}

}  // namespace ov::intel_cpu
