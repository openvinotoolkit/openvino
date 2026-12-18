// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_gathermatmul_executor.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <oneapi/dnnl/dnnl.hpp>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "cpu/x64/cpu_isa_traits.hpp"
#include "cpu_memory.h"
#include "cpu_types.h"
#include "dnnl_extension_utils.h"
#include "memory_desc/cpu_memory_desc.h"
#include "memory_desc/cpu_memory_desc_utils.h"
#include "nodes/common/blocked_desc_creator.h"
#include "nodes/executors/common/offset_helper.hpp"
#include "nodes/executors/dnnl/dnnl_inner_product_gemm.hpp"
#include "nodes/executors/dnnl/dnnl_utils.hpp"
#include "nodes/executors/executor.hpp"
#include "nodes/executors/gathermatmul_config.hpp"
#include "nodes/executors/memory_arguments.hpp"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

using utils::InnerProduct;
using utils::InnerProductKey;

bool GatherMatmulDnnlExecutor::supports(const GatherMatmulConfig& config) {
    return utils::supports_inner_product(config.descs);
}

GatherMatmulDnnlExecutor::GatherMatmulDnnlExecutor(const GatherMatmulAttrs& attrs,
                                                   const MemoryArgs& memory,
                                                   const ExecutorContext::CPtr& context)
    : m_context(context) {
    const auto src_precision = memory.at(ARG_SRC)->getDesc().getPrecision();
    m_bf16AmxMode =
        (src_precision == ov::element::bf16 && dnnl::impl::cpu::x64::mayiuse(dnnl::impl::cpu::x64::avx512_core_amx));

    auto gemv =
        utils::prepare_gemv_inner_product(memory, context, attrs.dynamicQuantizationGroupSize, {ov::element::u3});
    m_weightsMemory = std::move(gemv.weights);
    m_scalesMemory = std::move(gemv.scales);
    m_zpMemory = std::move(gemv.zp);
    m_gemvImpl = std::move(gemv.impl);

    // The M > 1 GEMMs solve the GEMV problem on the weights layout the GEMV selected (the weights are
    // repacked to it); createGemm() sets the row count.
    gemv.key.weights_md = m_gemvImpl->get_weights_md();
    m_gemmKey = std::make_shared<const InnerProductKey>(std::move(gemv.key));
    if (!m_bf16AmxMode) {
        InnerProductKey key = *m_gemmKey;
        key.concurrent = true;
        m_rowGemvImpl = getOrCreateInnerProduct(key);
    }

    // NOLINTNEXTLINE(cppcoreguidelines-prefer-member-initializer): depends on the GEMV primitive created above
    m_implType = m_gemvImpl->get_impl_type();
}

bool GatherMatmulDnnlExecutor::update(const MemoryArgs& memory) {
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& srcShape = srcMem->getStaticDims();
    // srcShape is [B, M, K]
    if (Dim{1} == srcShape[1]) {
        // If M is 1, we can skip the temporary buffer and execute GEMV in-place on the src buffer
        m_implType = m_gemvImpl->get_impl_type();
        return true;
    }
    const Dim M = utils::normalizeRowsBucket(srcShape[1]);
    const auto& creatorsMap = BlockedDescCreator::getCommonCreators();
    const auto srcPrc = srcMem->getDesc().getPrecision();

    const auto& dstMem = memory.at(ARG_DST);
    const auto& dstShape = dstMem->getStaticDims();

    m_tmpInputDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(srcPrc, Shape({M, srcShape[2]}));
    m_tmpOutputDesc =
        creatorsMap.at(LayoutType::ncsp)->createSharedDesc(dstMem->getDesc().getPrecision(), Shape({M, dstShape[2]}));

    const size_t srcSize = rnd_up(m_tmpInputDesc->getCurrentMemSize(), 64);
    const size_t totalSize = srcSize + m_tmpOutputDesc->getCurrentMemSize();
    auto scratchPadDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(ov::element::u8, Shape({totalSize}));
    m_tmpInpBuffer = m_context->getScratchPad()->createScratchPadMem(scratchPadDesc);

    // The GEMMs are created in execute(), each sized to the rows its gather index receives, so the oneDNN
    // primitive that will run is not known here. DNNL_VERBOSE reports the implementation.
    m_implType = impl_desc_type::unknown;
    return true;
}

utils::InnerProductPtr GatherMatmulDnnlExecutor::getOrCreateInnerProduct(const InnerProductKey& key) const {
    const auto& eng = m_context->getEngine();
    const auto threadPool = m_context->getThreadPool();
    utils::InnerProductPtr impl;
    std::tie(impl, std::ignore) =
        m_context->getRuntimeCache()->getOrCreate(key, [&eng, &threadPool](const InnerProductKey& k) {
            return std::make_shared<InnerProduct>(eng, threadPool, k);
        });
    return impl;
}

utils::InnerProductPtr GatherMatmulDnnlExecutor::createGemm(size_t rows) const {
    OPENVINO_ASSERT(m_gemmKey, "GEMM key is not initialized");
    InnerProductKey key = *m_gemmKey;
    key.src_md = dnnl::memory::desc({static_cast<dnnl::memory::dim>(rows), key.src_md.get_dims()[1]},
                                    key.src_md.get_data_type(),
                                    dnnl::memory::format_tag::ab);
    return getOrCreateInnerProduct(key);
}

void GatherMatmulDnnlExecutor::execute(const MemoryArgs& memory) {
    const auto& cpu_parallel = m_context->getCpuParallel();
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& biasMem = memory.at(ARG_BIAS);
    const auto& indexMem = memory.at(ARG_SRC_1);
    const auto& dstMem = memory.at(ARG_DST);

    const auto& indexShape = indexMem->getStaticDims();
    size_t M = indexShape[0];
    size_t indices_size = indexShape[1];

    auto src_offset = OffsetHelper::createOffsetHelper(srcMem);
    auto dst_offset = OffsetHelper::createOffsetHelper(dstMem);
    auto wei_offset = OffsetHelper::createOffsetHelper(m_weightsMemory);
    auto bias_offset = OffsetHelper::createOffsetHelper(biasMem);
    auto scale_offset = OffsetHelper::createOffsetHelper(m_scalesMemory);
    auto zp_offset = OffsetHelper::createOffsetHelper(m_zpMemory);
    auto index_offset = OffsetHelper::createOffsetHelper(indexMem);

    const size_t gather_axis_size = m_weightsMemory->getStaticDims()[0];

    if (M > 1) {
        std::vector<std::pair<int32_t, int32_t>> gather_idx_map(gather_axis_size * M);
        std::vector<int32_t> elements_per_gather_indx(gather_axis_size, 0);
        for (size_t m = 0; m < M; m++) {
            const auto* gather_ids = static_cast<const int32_t*>(index_offset(m));
            for (size_t i = 0; i < indices_size; i++) {
                int32_t gather_axis_index = gather_ids[i];
                OPENVINO_ASSERT(gather_axis_index >= 0 && static_cast<size_t>(gather_axis_index) < gather_axis_size,
                                "Invalid gather_id ",
                                gather_axis_index,
                                " for m ",
                                m);
                auto& index = elements_per_gather_indx[gather_axis_index];
                gather_idx_map[gather_axis_index * M + index] = {m, i};
                index++;
            }
        }

        OPENVINO_ASSERT(m_tmpInpBuffer, "Temporary input/output memory is not created");
        OPENVINO_ASSERT(m_tmpInputDesc, "Temporary input memory desc is not created");
        OPENVINO_ASSERT(m_tmpOutputDesc, "Temporary output memory desc is not created");

        const auto element_size = m_tmpInputDesc->getPrecision().size();
        // The primitive output follows the ARG_DST precision, which may differ from the source (e.g. bf16 -> f32)
        const auto dst_element_size = m_tmpOutputDesc->getPrecision().size();
        const auto K_size = m_tmpInputDesc->getShape().getStaticDims()[1];
        const auto M_size = m_tmpInputDesc->getShape().getStaticDims()[0];
        const auto N_size = dstMem->getStaticDims()[2];

        auto* input_ptr = m_tmpInpBuffer->getDataAs<uint8_t>();
        auto* output_ptr = input_ptr + rnd_up(m_tmpInputDesc->getCurrentMemSize(), 64);

        Memory tmpInput(m_context->getEngine(), m_tmpInputDesc, m_tmpInpBuffer->getMemoryBlock());
        Memory tmpOutput(m_context->getEngine(), m_tmpOutputDesc, output_ptr);

        auto tmp_input_offset = OffsetHelper::createOffsetHelper(tmpInput);
        auto tmp_dst_offset = OffsetHelper::createOffsetHelper(tmpOutput);

        // Gather indices with the same rounded row count share one GEMM within this call. The runtime cache
        // keeps the primitives across calls.
        std::unordered_map<size_t, utils::InnerProductPtr> gemmBySize;
        // On AMX a GEMM is cheap even for a few rows; elsewhere experts with fewer rows run per-row GEMV.
        const size_t min_rows_for_gemm = m_bf16AmxMode ? 1 : 4;
        // Few rows: per-row GEMV is cheaper than gathering, padding, and scattering them for a GEMM.
        // A decode step of N requests is M = N, so most experts get one or two rows. Such a GEMV is too small to
        // keep all threads busy, so several run at once, ordered by expert. oneDNN may still split each of them.
        struct GemvRow {
            size_t gather_axis_index;
            int32_t row_id;
            int32_t batch_index;
        };
        std::vector<GemvRow> gemv_rows;
        for (size_t gather_axis_index = 0; gather_axis_index < gather_axis_size; gather_axis_index++) {
            const size_t num_valid_rows = elements_per_gather_indx[gather_axis_index];
            if (num_valid_rows < min_rows_for_gemm) {
                for (size_t m = 0; m < num_valid_rows; ++m) {
                    const auto& [row_id, batch_index] = gather_idx_map[gather_axis_index * M + m];
                    gemv_rows.push_back({gather_axis_index, row_id, batch_index});
                }
            }
        }
        if (!gemv_rows.empty()) {
            const auto gemv_tasks =
                std::min(gemv_rows.size(), static_cast<size_t>(cpu_parallel->get_num_worker_threads()));
            m_rowGemvImpl->reserve_arg_sets(gemv_tasks);
            cpu_parallel->parallel_for(gemv_tasks, [&](size_t task) {
                size_t begin = 0;
                size_t end = 0;
                ov::splitter(gemv_rows.size(), gemv_tasks, task, begin, end);
                for (size_t i = begin; i < end; i++) {
                    const auto& row = gemv_rows[i];
                    m_rowGemvImpl->exec(task,
                                        src_offset(row.batch_index, row.row_id),
                                        dst_offset(row.batch_index, row.row_id),
                                        wei_offset(row.gather_axis_index),
                                        bias_offset(row.gather_axis_index),
                                        scale_offset(row.gather_axis_index),
                                        zp_offset(row.gather_axis_index));
                }
            });
        }
        for (size_t gather_axis_index = 0; gather_axis_index < gather_axis_size; gather_axis_index++) {
            const size_t num_valid_rows = elements_per_gather_indx[gather_axis_index];
            if (num_valid_rows < min_rows_for_gemm) {
                continue;  // ran as GEMVs above
            }
            OPENVINO_ASSERT(num_valid_rows <= M_size,
                            "GatherMatmul: a gather index received more rows than the input has");

            // Size the GEMM to the rows routed to this gather index (rounded up by normalizeRowsBucket), not to
            // the full input length: with top-k routing most rows of a full-length GEMM are zero padding.
            const size_t gemm_rows = utils::normalizeRowsBucket(num_valid_rows);
            auto& gemmImpl = gemmBySize[gemm_rows];
            if (!gemmImpl) {
                gemmImpl = createGemm(gemm_rows);
            }

            cpu_parallel->parallel_for(gemm_rows, [&](size_t m) {
                auto* dst_row = tmp_input_offset(m);
                if (m < num_valid_rows) {
                    const auto row_id = gather_idx_map[gather_axis_index * M + m].first;
                    const auto batch_index = gather_idx_map[gather_axis_index * M + m].second;
                    const auto* src_data = src_offset(batch_index, row_id);
                    std::memcpy(dst_row, src_data, K_size * element_size);
                } else {
                    std::memset(dst_row, 0, K_size * element_size);
                }
            });

            auto* src = tmp_input_offset.get_base();
            auto* dst = tmp_dst_offset.get_base();
            auto* wei = wei_offset(gather_axis_index);
            auto* bias = bias_offset(gather_axis_index);
            auto* scale = scale_offset(gather_axis_index);
            auto* zp = zp_offset(gather_axis_index);
            gemmImpl->exec(src, dst, wei, bias, scale, zp);

            cpu_parallel->parallel_for(num_valid_rows, [&](size_t m) {
                const auto* src_row = tmp_dst_offset(m);
                const auto row_id = gather_idx_map[gather_axis_index * M + m].first;
                const auto batch_index = gather_idx_map[gather_axis_index * M + m].second;
                auto* dst_row = dst_offset(batch_index, row_id);
                std::memcpy(dst_row, src_row, N_size * dst_element_size);
            });
        }
    } else {
        OPENVINO_ASSERT(m_gemvImpl, "GEMV implementation is not created");

        constexpr size_t m = 0;
        auto* gather_ids = static_cast<int32_t*>(index_offset(m));
        for (size_t i = 0; i < indices_size; i++) {
            int32_t gather_axis_index = gather_ids[i];
            OPENVINO_ASSERT(gather_axis_index >= 0 && static_cast<size_t>(gather_axis_index) < gather_axis_size,
                            "Invalid gather_id ",
                            gather_axis_index,
                            " for i ",
                            i);
            auto* src = src_offset(i, m);
            auto* dst = dst_offset(i, m);
            auto* wei = wei_offset(gather_axis_index);
            auto* bias = bias_offset(gather_axis_index);
            auto* scale = scale_offset(gather_axis_index);
            auto* zp = zp_offset(gather_axis_index);
            m_gemvImpl->exec(src, dst, wei, bias, scale, zp);
        }
    }
}

bool GatherMatmulDnnlExecutor::usesIndependentWeights(const IMemory& original) const {
    if (!m_weightsMemory || !m_weightsMemory->getSize() || !original.getSize()) {
        return false;
    }
    const auto packed = reinterpret_cast<uintptr_t>(m_weightsMemory->getData());
    const auto source = reinterpret_cast<uintptr_t>(original.getData());
    return packed && source && (packed < source ? source - packed >= m_weightsMemory->getSize()
                                                : packed - source >= original.getSize());
}

impl_desc_type GatherMatmulDnnlExecutor::implType() const {
    return m_implType;
}

}  // namespace ov::intel_cpu
