// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dnnl_gathermatmul_executor.hpp"

#include <algorithm>
#include <atomic>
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
#include "thread_pool_imp.hpp"
#include "utils/general_utils.h"
#include "utils/precision_support.h"

namespace ov::intel_cpu {

using utils::InnerProduct;
using utils::InnerProductKey;

namespace {

// The expert-parallel path cuts the rows routed to each gather index into tasks of at most this many rows, and
// every thread runs whole tasks with a one-core GEMM. Small tasks keep the threads busy when the row counts per
// gather index differ a lot.
constexpr size_t kExpertRowsPerTask = 64;
// utils::normalizeRowsBucket() rounds a task of at most kExpertRowsPerTask rows up to a multiple of 16, so the
// tasks need one one-core GEMM per height 16, 32, 48 and 64.
constexpr size_t kTaskHeightStep = 16;
constexpr size_t kTaskHeights = kExpertRowsPerTask / kTaskHeightStep;

}  // namespace

bool GatherMatmulDnnlExecutor::supports(const GatherMatmulConfig& config) {
    return utils::supports_inner_product(config.descs);
}

GatherMatmulDnnlExecutor::GatherMatmulDnnlExecutor(const GatherMatmulAttrs& attrs,
                                                   const MemoryArgs& memory,
                                                   const ExecutorContext::CPtr& context)
    : m_context(context) {
    const auto src_precision = memory.at(ARG_SRC)->getDesc().getPrecision();
    m_bf16AmxMode = src_precision == ov::element::bf16 && hasAmxBf16Support();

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
    size_t totalSize = srcSize + m_tmpOutputDesc->getCurrentMemSize();
    m_expertParallelOk =
        m_bf16AmxMode && initExpertParallel(srcShape[2], dstShape[2], srcPrc, dstMem->getDesc().getPrecision());
    if (m_expertParallelOk) {
        // Only one of the two paths runs in an execute() call, so they share one scratchpad region.
        totalSize = std::max(totalSize, m_epSlots * m_epSlotBytes);
        // Reserve the largest task list, so that execute() does not allocate: a gather index that receives r rows
        // makes ceil(r / kExpertRowsPerTask) tasks, so there are at most one task per gather index plus one per
        // kExpertRowsPerTask rows over all gather indices.
        const auto& indexShape = memory.at(ARG_SRC_1)->getStaticDims();
        const size_t routed_rows = indexShape[0] * indexShape[1];
        const size_t gather_axis_size = m_weightsMemory->getStaticDims()[0];
        m_epTasks.reserve(std::min(gather_axis_size, routed_rows) + div_up(routed_rows, kExpertRowsPerTask));
    }
    auto scratchPadDesc = creatorsMap.at(LayoutType::ncsp)->createSharedDesc(ov::element::u8, Shape({totalSize}));
    m_tmpInpBuffer = m_context->getScratchPad()->createScratchPadMem(scratchPadDesc);

    // The expert-parallel path runs only its one-core GEMMs, created once for all task heights: report the
    // implementation of the first one, so that the execution graph shows which path the node took. The
    // per-gather-index loop creates its GEMMs in execute(), each sized to the rows its gather index receives, so the
    // oneDNN primitive that will run is not known here. DNNL_VERBOSE reports the implementation.
    m_implType = m_expertParallelOk ? m_epGemms.front()->get_impl_type() : impl_desc_type::unknown;
    return true;
}

bool GatherMatmulDnnlExecutor::initExpertParallel(size_t K,
                                                  size_t N,
                                                  const ov::element::Type& src_precision,
                                                  const ov::element::Type& dst_precision) {
    if (!single_thread_stream_supported()) {
        return false;
    }
    if (!m_epGemmsTried) {
        m_epGemmsTried = true;
        std::vector<utils::InnerProductPtr> gemms;
        try {
            for (size_t i = 1; i <= kTaskHeights; i++) {
                auto gemm = createGemm(i * kTaskHeightStep, true);
                // The weights are packed once, for the layout the GEMV selected. A one-core GEMM that wants
                // another layout cannot use them, so the node keeps the per-gather-index loop.
                if (gemm->get_weights_md() != m_gemmKey->weights_md) {
                    return false;
                }
                gemms.push_back(std::move(gemm));
            }
        } catch (const dnnl::error&) {
            // No one-core implementation for this problem: keep the per-gather-index loop.
            return false;
        }
        m_epGemms = std::move(gemms);
    }
    if (m_epGemms.empty()) {
        return false;
    }

    size_t max_scratchpad = 0;
    for (const auto& gemm : m_epGemms) {
        max_scratchpad = std::max(max_scratchpad, gemm->scratchpad_size());
    }
    // One region per slot: the gathered input rows, the output rows, and the GEMM's scratchpad. The size does not
    // depend on the input length, because a task never has more than kExpertRowsPerTask rows. The output follows
    // the destination precision, which may differ from the source (e.g. bf16 -> f32).
    m_epInBytes = rnd_up(kExpertRowsPerTask * K * src_precision.size(), 64);
    m_epOutBytes = rnd_up(kExpertRowsPerTask * N * dst_precision.size(), 64);
    m_epSlotBytes = m_epInBytes + m_epOutBytes + rnd_up(max_scratchpad, 64);
    // execute() runs exactly this many slots, so a slot index always names a valid region, whatever number of
    // threads the parallel region gets.
    const auto slots = static_cast<size_t>(parallel_get_max_threads());
    // The one-core GEMMs come from the runtime cache, so nodes with the same key share them. Each GEMM keeps the
    // arguments and the stream of every slot, and reserve_single_thread_slots() creates only the missing ones, so
    // execute() creates none.
    for (const auto& gemm : m_epGemms) {
        gemm->reserve_single_thread_slots(slots);
    }
    m_epSlots = slots;
    return m_epSlots > 0;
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

utils::InnerProductPtr GatherMatmulDnnlExecutor::createGemm(size_t rows, bool single_thread) const {
    OPENVINO_ASSERT(m_gemmKey, "GEMM key is not initialized");
    InnerProductKey key = *m_gemmKey;
    key.src_md = dnnl::memory::desc({static_cast<dnnl::memory::dim>(rows), key.src_md.get_dims()[1]},
                                    key.src_md.get_data_type(),
                                    dnnl::memory::format_tag::ab);
    key.single_thread = single_thread;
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

        // No row threshold: on a 128-expert top-8 int4 MoE the expert-parallel path gave a shorter time to first
        // token at every input length from 2 to 128 rows, on 32 and on 96 cores (1.5 times at 2 rows). A single
        // row (M == 1) runs the GEMV below.
        if (m_expertParallelOk) {
            executeExpertParallel(memory, gather_idx_map, elements_per_gather_indx, M);
            return;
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

void GatherMatmulDnnlExecutor::executeExpertParallel(const MemoryArgs& memory,
                                                     const std::vector<std::pair<int32_t, int32_t>>& gather_idx_map,
                                                     const std::vector<int32_t>& rows_per_gather_index,
                                                     size_t M) {
    const auto& srcMem = memory.at(ARG_SRC);
    const auto& dstMem = memory.at(ARG_DST);
    const auto src_offset = OffsetHelper::createOffsetHelper(srcMem);
    const auto dst_offset = OffsetHelper::createOffsetHelper(dstMem);
    const auto wei_offset = OffsetHelper::createOffsetHelper(m_weightsMemory);
    const auto bias_offset = OffsetHelper::createOffsetHelper(memory.at(ARG_BIAS));
    const auto scale_offset = OffsetHelper::createOffsetHelper(m_scalesMemory);
    const auto zp_offset = OffsetHelper::createOffsetHelper(m_zpMemory);

    const size_t element_size = srcMem->getDesc().getPrecision().size();
    // The GEMM output follows the ARG_DST precision, which may differ from the source (e.g. bf16 -> f32)
    const size_t dst_element_size = dstMem->getDesc().getPrecision().size();
    const size_t K_size = srcMem->getStaticDims().back();
    const size_t N_size = dstMem->getStaticDims().back();

    // update() reserved the largest task list, so clear() and push_back() do not allocate.
    m_epTasks.clear();
    for (size_t gather_index = 0; gather_index < rows_per_gather_index.size(); gather_index++) {
        const auto rows = static_cast<size_t>(rows_per_gather_index[gather_index]);
        for (size_t start = 0; start < rows; start += kExpertRowsPerTask) {
            m_epTasks.push_back({gather_index, start, std::min(kExpertRowsPerTask, rows - start)});
        }
    }
    // Largest tasks first, so the tasks that start last are short and the threads finish close together. The
    // (gather_index, start) tie-breaker gives the same order as a stable sort of the list above, and std::sort needs
    // no scratch allocation (std::stable_sort does).
    std::sort(m_epTasks.begin(), m_epTasks.end(), [](const ExpertTask& a, const ExpertTask& b) {
        return std::tie(b.rows, a.gather_index, a.start) < std::tie(a.rows, b.gather_index, b.start);
    });

    OPENVINO_ASSERT(m_tmpInpBuffer && m_tmpInpBuffer->getSize() >= m_epSlots * m_epSlotBytes,
                    "GatherMatmul: the expert-parallel work areas are not allocated");
    OPENVINO_ASSERT(std::all_of(m_epGemms.begin(),
                                m_epGemms.end(),
                                [this](const utils::InnerProductPtr& gemm) {
                                    return gemm->single_thread_slots() >= m_epSlots;
                                }),
                    "GatherMatmul: the one-core GEMMs have fewer slots than the expert-parallel path runs");
    auto* const regions = m_tmpInpBuffer->getDataAs<uint8_t>();

    std::atomic<size_t> next_task{0};
    m_context->getCpuParallel()->parallel_for(m_epSlots, [&](size_t slot) {
        uint8_t* const input = regions + slot * m_epSlotBytes;
        uint8_t* const output = input + m_epInBytes;
        uint8_t* const scratchpad = output + m_epOutBytes;
        for (size_t t = next_task.fetch_add(1); t < m_epTasks.size(); t = next_task.fetch_add(1)) {
            const auto& task = m_epTasks[t];
            const size_t height = utils::normalizeRowsBucket(task.rows);
            const size_t height_index = height / kTaskHeightStep - 1;
            for (size_t m = 0; m < height; m++) {
                auto* dst_row = input + m * K_size * element_size;
                if (m < task.rows) {
                    const auto& [row_id, batch_index] = gather_idx_map[task.gather_index * M + task.start + m];
                    std::memcpy(dst_row, src_offset(batch_index, row_id), K_size * element_size);
                } else {
                    std::memset(dst_row, 0, K_size * element_size);
                }
            }
            m_epGemms[height_index]->exec_single_thread(slot,
                                                        input,
                                                        output,
                                                        wei_offset(task.gather_index),
                                                        bias_offset(task.gather_index),
                                                        scale_offset(task.gather_index),
                                                        zp_offset(task.gather_index),
                                                        scratchpad);
            for (size_t m = 0; m < task.rows; m++) {
                const auto& [row_id, batch_index] = gather_idx_map[task.gather_index * M + task.start + m];
                std::memcpy(dst_offset(batch_index, row_id),
                            output + m * N_size * dst_element_size,
                            N_size * dst_element_size);
            }
        }
    });
}

impl_desc_type GatherMatmulDnnlExecutor::implType() const {
    return m_implType;
}

}  // namespace ov::intel_cpu
