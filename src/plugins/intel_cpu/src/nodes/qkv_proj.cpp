// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "qkv_proj.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <vector>

#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/runtime/system_conf.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "transformations/cpu_opset/x64/op/qkv_proj.hpp"
#include "utils/debug_capabilities.h"
#include "utils/general_utils.h"

#if defined(OPENVINO_ARCH_X86) || defined(OPENVINO_ARCH_X86_64)
#    include <algorithm>
#    include <type_traits>
#    include <utility>

#    include "cpu_memory.h"
#    include "dnnl_scratch_pad.h"
#    include "kernels/x64/mlp_utils.hpp"
#    include "memory_desc/blocked_memory_desc.h"
#    include "memory_desc/cpu_blocked_memory_desc.h"
#    include "nodes/common/cpu_convert.h"
#    include "openvino/core/shape.hpp"
#    include "openvino/core/type/bfloat16.hpp"
#    include "openvino/core/type/float16.hpp"
#    include "utils/plain_tensor.hpp"
#endif

#if defined(OPENVINO_ARCH_X86_64)
#    include "nodes/kernels/x64/mlp_kernel.hpp"
#endif

#include "openvino/core/parallel.hpp"

using namespace dnnl::impl;
using namespace dnnl::impl::utils;

namespace ov::intel_cpu::node {

#if defined(OPENVINO_ARCH_X86_64)

// bf16 weights are converted here, not by a Reorder in the graph, so the f16 copy is freed after the repack
static void convert_bf16_weights_to_f16(PlainTensor& w) {
    if (w.get_precision() != ov::element::bf16) {
        return;
    }
    OPENVINO_ASSERT(w.is_dense());
    PlainTensor w_f16;
    w_f16.resize<ov::float16>(w.shape());
    cpu_parallel_convert(w.ptr_v(), w_f16.ptr_v(), ov::element::bf16, ov::element::f16, shape_size(w.shape()));
    w = w_f16;
}

static std::vector<int> allocate_workers(const std::vector<int>& grouped_works, int n_workers) {
    auto n_groups = grouped_works.size();
    // allocate 1 worker for each group
    std::vector<int> g_workers(n_groups, 1);
    size_t left_workers = n_workers - n_groups;

    for (size_t i = 0; i < left_workers; i++) {
        // which group is working hardest?
        float hardest_works = 0;
        size_t hardest_group = 0;
        for (size_t g = 0; g < n_groups; g++) {
            auto works = static_cast<float>(grouped_works[g]) / g_workers[g];
            if (hardest_works < works) {
                hardest_works = works;
                hardest_group = g;
            }
        }
        g_workers[hardest_group]++;
    }

    return g_workers;
}

template <typename T>
struct QKVProjection::Executor : public QKVProjection::ExecutorBase {
    std::vector<Work> works;
    QKVProjection* m_node;
    DnnlScratchPadPtr m_scrachPad;
    MemoryPtr m_scratchMem;
    uint8_t* m_scratch_base = nullptr;
    int m_M = 0;
    size_t m_threads_num = 0LU;

    MatrixDynQuantPerRow m_quant_act;

    WeightBuffer wbuffer;

    Executor(QKVProjection* pnode, DnnlScratchPadPtr scrachPad) : m_node(pnode), m_scrachPad(std::move(scrachPad)) {
        PlainTensor w0(pnode->getSrcMemoryAtPort(1));
        PlainTensor w1(pnode->getSrcMemoryAtPort(2));
        PlainTensor w2(pnode->getSrcMemoryAtPort(3));
        convert_bf16_weights_to_f16(w0);
        if (!m_node->m_config.weights_combined) {
            convert_bf16_weights_to_f16(w1);  // combined q/k/v is read from w0 only
            convert_bf16_weights_to_f16(w2);
        }

        // in quantized mode, weights are already quantized in per-OC mode into INT8
        // and activations will be dynamically per-token quantized and using AMX-INT8 to get the result
        bool quantized_int8 = m_node->m_config.quantized;

        auto cache_blk_k_size = CACHE_BLK_K_SIZE;
        auto weight_element_size = quantized_int8 ? sizeof(int8_t) : sizeof(ov::float16);

        auto K = w0.size(1);
        OPENVINO_ASSERT((K % cache_blk_k_size) == 0);
        m_threads_num = parallel_get_max_threads();
        auto num_blk_K = K / cache_blk_k_size;
        int stride_in_bytes = K * weight_element_size;

        works.resize(m_threads_num);

        int cur_work_id = 0;
        auto create_works = [&](void* pw, int output_id, int N, int valid_nthr) {
            // split task on more cores is better on TBB
            OPENVINO_ASSERT((N % REG_BLK_N_SIZE) == 0);
            auto num_blk_N = N / REG_BLK_N_SIZE;
            auto blkN_per_thread = (num_blk_N) / valid_nthr;
            auto blkN_leftover = num_blk_N - (blkN_per_thread * valid_nthr);
            auto start_blkN = 0;

            for (int ithr = 0; ithr < valid_nthr; ithr++) {
                auto blkN = std::min(num_blk_N - start_blkN, blkN_per_thread);
                if (blkN_leftover > 0) {
                    blkN_leftover--;
                    blkN++;
                }
                if (blkN) {
                    auto& work = works[cur_work_id++];
                    work.blk_K_size = cache_blk_k_size;
                    work.n0 = (start_blkN)*REG_BLK_N_SIZE;
                    work.n1 = (start_blkN + blkN) * REG_BLK_N_SIZE;
                    work.BN = blkN * REG_BLK_N_SIZE;
                    work.k0 = 0;
                    work.k1 = cache_blk_k_size * num_blk_K;
                    work.output_id = output_id;
                    work.p_raw_weights = pw;
                    work.quant_i8 = quantized_int8;
                    work.is_f16 = std::is_same_v<T, ov::float16>;
                }
                start_blkN += blkN;
            }
        };
        auto proj_size0 = m_node->m_config.proj_size0;
        auto proj_size1 = m_node->m_config.proj_size1;
        auto proj_size2 = m_node->m_config.proj_size2;
        auto n_group_workers = allocate_workers({proj_size0, proj_size1, proj_size2}, m_threads_num);

        if (m_node->m_config.weights_combined) {
            auto* ptr_weights = reinterpret_cast<int8_t*>(w0.ptr_v());
            create_works(ptr_weights, 0, proj_size0, n_group_workers[0]);
            ptr_weights += proj_size0 * stride_in_bytes;
            create_works(ptr_weights, 1, proj_size1, n_group_workers[1]);
            ptr_weights += proj_size1 * stride_in_bytes;
            create_works(ptr_weights, 2, proj_size2, n_group_workers[2]);
        } else {
            create_works(w0.ptr_v(), 0, proj_size0, n_group_workers[0]);
            create_works(w1.ptr_v(), 1, proj_size1, n_group_workers[1]);
            create_works(w2.ptr_v(), 2, proj_size2, n_group_workers[2]);
        }

        DEBUG_LOG("QKVProj hidden_size=",
                  K,
                  " proj_sizes=",
                  proj_size0,
                  ",",
                  proj_size1,
                  ",",
                  proj_size2,
                  " used_nthr=",
                  cur_work_id);

        wbuffer.alloc(works, weight_element_size);

        ov::parallel_nt_static(m_threads_num, [&](const size_t ithr, [[maybe_unused]] const size_t nthr) {
            auto& work = works[ithr];
            if (work) {
                if (quantized_int8) {
                    work.setup(wbuffer.get<int8_t>(ithr),
                               reinterpret_cast<int8_t*>(work.p_raw_weights),
                               stride_in_bytes,
                               true);
                } else {
                    work.setup(wbuffer.get<T>(ithr),
                               reinterpret_cast<ov::float16*>(work.p_raw_weights),
                               stride_in_bytes);
                }
            }
        });
        // p_raw_weights may point into the f16 copies of bf16 weights, freed on return; the works use wbuffer only.
        for (auto& work : works) {
            work.p_raw_weights = nullptr;
        }
    }

    void setM(int M) {
        uint8_t* cur_scratch_base = nullptr;
        if (m_scratchMem) {
            cur_scratch_base = m_scratchMem->getDataAs<uint8_t>();
        }
        // new M larger than previous or the scratch pointer is changed after the following allocation
        if (m_M < M || cur_scratch_base != m_scratch_base) {
            ScratchBuffAllocator allocator;
            for (auto& work : works) {
                if (work) {
                    auto C_size = work.set_C(M, reinterpret_cast<float*>(cur_scratch_base));
                    allocator.register_allocation(C_size, [&](void* ptr) {
                        work.set_C(M, reinterpret_cast<float*>(ptr));
                    });
                }
            }

            if (m_node->m_config.quantized) {
                m_quant_act.M = M;
                m_quant_act.K = m_node->m_config.hidden_size;
                allocator.register_allocation(m_quant_act.size(), [&](void* ptr) {
                    m_quant_act.setup(ptr);
                });
            }

            // make sure scratch is big enough
            auto newMemDesc = std::make_shared<CpuBlockedMemoryDesc>(ov::element::u8, Shape{allocator.size()});
            m_scratchMem = m_scrachPad->createScratchPadMem(newMemDesc);
            m_scratch_base = m_scratchMem->getDataAs<uint8_t>();

            allocator.finalize(m_scratch_base);
            m_M = M;
        }
    }

    void execute() override {
        static ReduceAdd2bh jit_cvt(false, std::is_same_v<T, ov::float16>);

        auto input = m_node->getSrcMemoryAtPort(0);
        const auto& ishape = input->getStaticDims();
        auto* psrc0 = input->getDataAs<uint8_t>();
        int M = shape_size(ishape) / ishape[ishape.size() - 1];
        auto* dst0 = m_node->getDstMemoryAtPort(0)->getDataAs<T>();
        auto* dst1 = m_node->getDstMemoryAtPort(1)->getDataAs<T>();
        auto* dst2 = m_node->getDstMemoryAtPort(2)->getDataAs<T>();

        float* w_scale[3];

        if (m_node->m_config.quantized) {
            w_scale[0] = m_node->getSrcMemoryAtPort(4)->getDataAs<float>();
            if (m_node->m_config.weights_combined) {
                w_scale[1] = w_scale[0] + m_node->m_config.proj_size0;
                w_scale[2] = w_scale[1] + m_node->m_config.proj_size1;
            } else {
                w_scale[1] = m_node->getSrcMemoryAtPort(5)->getDataAs<float>();
                w_scale[2] = m_node->getSrcMemoryAtPort(6)->getDataAs<float>();
            }
        }

        const auto& srcStrides = input->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& dstStrides0 = m_node->getDstMemoryAtPort(0)->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& dstStrides1 = m_node->getDstMemoryAtPort(1)->getDescWithType<BlockedMemoryDesc>()->getStrides();
        const auto& dstStrides2 = m_node->getDstMemoryAtPort(2)->getDescWithType<BlockedMemoryDesc>()->getStrides();

        // leading dims are flattened into M, so rows are strided by the second-to-last dim for any rank >= 2
        int src_row_stride = srcStrides[srcStrides.size() - 2];
        int stride_src = src_row_stride * sizeof(T);
        auto stride_dst_0 = dstStrides0[dstStrides0.size() - 2];
        auto stride_dst_1 = dstStrides1[dstStrides1.size() - 2];
        auto stride_dst_2 = dstStrides2[dstStrides2.size() - 2];

        auto asym = true;
        for (int m = 0; m < M;) {
            int BM = std::min(M - m, CACHE_BLK_M_SIZE);

            setM(BM);

            // dynamic quantize input tensor A[m0:m1, :] into scratch buffer
            // because it's being shared by all kernels
            uint8_t* pA = psrc0;
            auto strideA = stride_src;
            if (m_node->m_config.quantized) {
                // quantize psrc0 into m_quantized_act buffer
                // per-token asym
                m_quant_act.quantize(BM, reinterpret_cast<T*>(psrc0), src_row_stride);
                pA = reinterpret_cast<uint8_t*>(m_quant_act.data);
                strideA = m_quant_act.K;
            }

            ov::parallel_nt_static(m_threads_num, [&](const size_t ithr, [[maybe_unused]] const size_t nthr) {
                auto& work = works[ithr];
                if (work) {
                    work.run(BM, pA, strideA);

                    // determine destination buffer
                    T* dst = nullptr;
                    int stride_dst = 0;

                    if (work.output_id == 0) {
                        dst = dst0 + work.n0;
                        stride_dst = stride_dst_0;
                    }
                    if (work.output_id == 1) {
                        dst = dst1 + work.n0;
                        stride_dst = stride_dst_1;
                    }
                    if (work.output_id == 2) {
                        dst = dst2 + work.n0;
                        stride_dst = stride_dst_2;
                    }

                    auto* src = work.m_C.template ptr<float>();
                    auto stride_src = work.m_C.stride(0);
                    if (m_node->m_config.quantized) {
                        // dequantize output & convert to f32 in-place
                        auto* p_wsum = work.w_sum_per_oc.template ptr<float>();
                        ov::Extensions::Cpu::XARCH::llm_mlp_dequantize_i32_f32(BM,
                                                                               work.BN,
                                                                               reinterpret_cast<int32_t*>(src),
                                                                               stride_src,
                                                                               src,
                                                                               stride_src,
                                                                               m_quant_act.scale,
                                                                               m_quant_act.zp,
                                                                               p_wsum,
                                                                               w_scale[work.output_id] + work.n0,
                                                                               asym);
                    }
                    // compress accumulation result into target
                    jit_cvt.call(src, stride_src, dst, stride_dst, BM, work.BN);
                }
            });
            m += BM;
            psrc0 += BM * stride_src;
            dst0 += BM * stride_dst_0;
            dst1 += BM * stride_dst_1;
            dst2 += BM * stride_dst_2;
        }
    }
};
#else
template <typename T>
struct QKVProjection::Executor : public QKVProjection::ExecutorBase {
    QKVProjection* m_pnode;
    explicit Executor(QKVProjection* pnode) : m_pnode(pnode) {}
    void execute() override {}
};
#endif

void QKVProjection::createPrimitive() {
    auto rtPrecision = getInputPrecisions()[0];
#ifdef OPENVINO_ARCH_X86_64
    if (rtPrecision == ov::element::bf16) {
        m_executor = std::make_shared<Executor<ov::bfloat16>>(this, context->getScratchPad());
    } else if (rtPrecision == ov::element::f16) {
        m_executor = std::make_shared<Executor<ov::float16>>(this, context->getScratchPad());
    }
#endif
    if (!m_executor) {
        CPU_NODE_THROW("Executor creation fails with precision " + rtPrecision.to_string());
    }
}

void QKVProjection::execute([[maybe_unused]] const dnnl::stream& strm) {
    m_executor->execute();
}

QKVProjection::QKVProjection(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;

    const auto& config = context->getConfig();
    size_t concurrency = config.streamExecutorConfig.get_threads_per_stream();
    if (concurrency == 0) {
        concurrency = parallel_get_max_threads();
    }

    if (!isSupportedOperation(op, errorMessage, concurrency, config.fcDynamicQuantizationGroupSize)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    const auto node = ov::as_type_ptr<const QKVProjectionNode>(op);
    m_config = node->get_config();
}

void QKVProjection::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }

    std::vector<PortConfigurator> inPortConfigs;
    std::vector<PortConfigurator> outPortConfigs;

    auto rtPrecision = getOriginalInputPrecisionAtPort(0);

    if (rtPrecision == ov::element::f32) {
        // fallback to supported precision if possible
        if (ov::with_cpu_x86_avx512_core_amx_fp16()) {
            rtPrecision = ov::element::f16;
        } else if (ov::with_cpu_x86_avx512_core_amx()) {
            rtPrecision = ov::element::bf16;
        }
    }

    CPU_NODE_ASSERT(any_of(rtPrecision, ov::element::bf16, ov::element::f16), "Unexpected rtPrecision:", rtPrecision);

    if (m_config.quantized) {
        auto weightPrecision = ov::element::i8;
        auto wScalePrecision = ov::element::f32;

        inPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getInputShapeAtPort(0), false, -1);      // input
        inPortConfigs.emplace_back(LayoutType::ncsp, weightPrecision, getInputShapeAtPort(1), false, -1);  // q_proj
        inPortConfigs.emplace_back(LayoutType::ncsp, weightPrecision, getInputShapeAtPort(2), false, -1);  // k_proj
        inPortConfigs.emplace_back(LayoutType::ncsp, weightPrecision, getInputShapeAtPort(3), false, -1);  // v_proj
        inPortConfigs.emplace_back(LayoutType::ncsp,
                                   wScalePrecision,
                                   getInputShapeAtPort(4),
                                   false,
                                   -1);  // q_proj deq-scale per-OC
        inPortConfigs.emplace_back(LayoutType::ncsp,
                                   wScalePrecision,
                                   getInputShapeAtPort(5),
                                   false,
                                   -1);  // k_proj deq-scale per-OC
        inPortConfigs.emplace_back(LayoutType::ncsp,
                                   wScalePrecision,
                                   getInputShapeAtPort(6),
                                   false,
                                   -1);  // v_proj deq-scale per-OC

        // initialize output port
        outPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getOutputShapeAtPort(0), false, -1);
        outPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getOutputShapeAtPort(1), false, -1);
        outPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getOutputShapeAtPort(2), false, -1);
    } else {
        // bf16 weights are converted to f16 by the executor, other weights by a Reorder
        auto weightPrecision = [&](size_t port) {
            return getOriginalInputPrecisionAtPort(port) == ov::element::bf16 ? ov::element::bf16 : ov::element::f16;
        };

        // initialize input ports
        inPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getInputShapeAtPort(0), false, -1);         // input
        inPortConfigs.emplace_back(LayoutType::ncsp, weightPrecision(1), getInputShapeAtPort(1), false, -1);  // q_proj
        inPortConfigs.emplace_back(LayoutType::ncsp, weightPrecision(2), getInputShapeAtPort(2), false, -1);  // k_proj
        inPortConfigs.emplace_back(LayoutType::ncsp, weightPrecision(3), getInputShapeAtPort(3), false, -1);  // v_proj

        // initialize output port
        outPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getOutputShapeAtPort(0), false, -1);
        outPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getOutputShapeAtPort(1), false, -1);
        outPortConfigs.emplace_back(LayoutType::ncsp, rtPrecision, getOutputShapeAtPort(2), false, -1);
    }

    addSupportedPrimDesc(inPortConfigs, outPortConfigs, impl_desc_type::ref_any);
}

bool QKVProjection::isSupportedOperation([[maybe_unused]] const std::shared_ptr<const ov::Node>& op,
                                         [[maybe_unused]] std::string& errorMessage,
                                         [[maybe_unused]] int concurrency,
                                         [[maybe_unused]] uint64_t fcDynamicQuantizationGroupSize) noexcept {
#if defined(OPENVINO_ARCH_X86_64)
    try {
        const auto node_qkv = ov::as_type_ptr<const QKVProjectionNode>(op);
        if (node_qkv) {
            if (concurrency > 0) {
                if (concurrency < 3) {
                    errorMessage = "QKVProjection needs at least 3 cores to work";
                    return false;
                }
                // NOLINTNEXTLINE(bugprone-integer-division)
                float unbalance_ratio = static_cast<float>(concurrency % 3) / static_cast<float>(concurrency / 3);
                if (unbalance_ratio > 0.2F) {
                    errorMessage = "QKVProjection needs number of cores to be nearly multiple of 3";
                    return false;
                }
            }
            const auto& config = node_qkv->get_config();
            if ((config.hidden_size % CACHE_BLK_K_SIZE) != 0) {
                errorMessage = "QKVProjection input channel size is not multiple of cache blocking size";
                return false;
            }

            if (config.hidden_size < 1536) {
                // this threashold is determined by Qwen1.5B
                errorMessage = "QKVProjection input channel size is too small";
                return false;
            }

            if (config.quantized && (fcDynamicQuantizationGroupSize < static_cast<uint64_t>(config.hidden_size))) {
                errorMessage = "QKVProjection input channel only support per-token dynamic quantization";
                return false;
            }

            auto reg_blk_k_size = node_qkv->get_config().quantized ? REG_BLK_K_SIZE_I8 : REG_BLK_K_SIZE;
            if ((config.proj_size0 % reg_blk_k_size) != 0) {
                errorMessage = "QKVProjection 1st proj output channel size is not multiple of register blocking size";
                return false;
            }
            if ((config.proj_size1 % reg_blk_k_size) != 0) {
                errorMessage = "QKVProjection 2nd proj output channel size is not multiple of register blocking size";
                return false;
            }
            if ((config.proj_size2 % reg_blk_k_size) != 0) {
                errorMessage = "QKVProjection 3rd proj output channel size is not multiple of register blocking size";
                return false;
            }
        } else {
            errorMessage = "Only QKVProjection operation is supported";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
#else
    return false;
#endif
}

}  // namespace ov::intel_cpu::node
