// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
#include "moe_3gemm_dyn_quan.hpp"
#include "moe_3gemm_int3_gemm.hpp"
#include "moe_3gemm_int3_gemv.hpp"
#include "moe_otd_runtime.hpp"
#include "moe_3gemm_swiglu_opt.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "lru_cache.hpp"
#include "expert_weight_providers.hpp"
#ifdef OV_GPU_WITH_OCL_RT
#include "residency/moe_lookahead_registry.hpp"
#endif
// clang-format on

using ov::intel_gpu::ocl::moe::get_slot_layout;
using ov::intel_gpu::ocl::moe::has_contiguous_expert_slices;
using ov::intel_gpu::ocl::moe::IExpertWeightProvider;
using ov::intel_gpu::ocl::moe::is_per_expert;
using ov::intel_gpu::ocl::moe::OffloadExpertWeightProvider;
using ov::intel_gpu::ocl::moe::ResidentExpertWeightProvider;
using ov::intel_gpu::ocl::moe::RoutedWeightViews;

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
#    include <algorithm>
#    include <array>
#    include <chrono>
#    include <cstdint>
#    include <cstdlib>
#    include <fstream>
#    include <initializer_list>
#    include <iostream>
#    include <iterator>
#    include <limits>
#    include <mutex>
#    include <numeric>
#    include <oneapi/dnnl/dnnl.hpp>
#    include <oneapi/dnnl/dnnl_ocl.hpp>
#    include <sstream>
#    include <string_view>
#    include <thread>
#    include <tuple>
#    include <utility>

#    include "../primitive_ocl_base.hpp"
#    include "../utils/kernel_generator.hpp"
#    include "common_utils/jitter.hpp"
#    include "impls/onednn/grouped_matmul_helper.hpp"
#    include "impls/onednn/utils.hpp"
#    include "intel_gpu/graph/kernel_impl_params.hpp"
#    include "intel_gpu/primitives/moe_3gemm_fused_compressed.hpp"
#    include "intel_gpu/runtime/lru_cache.hpp"
#    include "intel_gpu/runtime/stream.hpp"
#    include "moe_3gemm_fused_inst.h"
#    include "ocl_v2/utils/jitter.hpp"
#    include "primitive_inst.h"
#    ifdef OV_GPU_WITH_OCL_RT
#        include "runtime/ocl/ocl_stream.hpp"
#    endif

namespace ov::intel_gpu::ocl {

namespace {

using namespace ov::intel_gpu::ocl;

// Bring shared onednn matmul wrappers into this anonymous namespace so existing call sites
// that reference `onednn_matmul`, `onednn_linear`, etc. unqualified continue to compile after
// the definitions moved to impls/onednn/grouped_matmul_helper.hpp.
using cldnn::onednn::convert_data_type;
using cldnn::onednn::onednn_linear;
using cldnn::onednn::onednn_matmul;

inline dnnl::algorithm moe_activation_to_dnnl_algo(ov::op::internal::MOE::Activation_type act) {
    switch (act) {
    case ov::op::internal::MOE::Activation_type::GEGLU_TANH:
        return dnnl::algorithm::eltwise_gelu_tanh;
    case ov::op::internal::MOE::Activation_type::GEGLU_ERF:
        return dnnl::algorithm::eltwise_gelu_erf;
    case ov::op::internal::MOE::Activation_type::SWIGLU:
    default:
        return dnnl::algorithm::eltwise_swish;
    }
}

// GEMM implementation of a token-count regime. Fixed at impl creation, see moe_3gemm_swiglu_opt_impl().
enum class MoeGemmImpl : uint8_t {
    batched_gemv,       // OCL batched GEMV kernels, decode only
    int3_batched_gemv,  // OCL batched GEMV kernels for u3 weights (moe_3gemm_int3.cl), decode only
    grouped_gemm,       // one OneDNN grouped matmul per GEMM layer, on f16 activations or, above
                        // dyn_quan_threshold tokens where onednn_dyn_quan allows it, on those of MoE3GemmDynQuan
    int3_grouped_gemm,  // the grouped GEMM path for u3 weights on dynamically quantized activations (MoE3GemmDynQuan) and
                        // the moe_3gemm_int3_gemm.cl GEMMs instead of OneDNN; grouped_gemm at most dyn_quan_threshold tokens
    per_expert_onednn,  // OneDNN matmul per activated expert, prefill only
};

// Both share the routing masks, the expert-sorted rows and the scatter of the grouped GEMM path
bool is_grouped_gemm(MoeGemmImpl impl) {
    return impl == MoeGemmImpl::grouped_gemm || impl == MoeGemmImpl::int3_grouped_gemm;
}

class MoE3GemmSwigluGather : public KernelGenerator {
public:
    MoE3GemmSwigluGather() : KernelGenerator("moe_3gemm_swiglu_fuse", "gather") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        auto& engine = params.prog->get_engine();
        const auto& info = engine.get_device_info();
        jit.make("GATHER_ENABLE", 1);
        jit.make("HIDDEN_SIZE", desc->_config.hidden_size);
        jit.make("MOE_DTYPE", params.get_input_layout(0).data_type == ov::element::f16 ? "half" : "float");
        jit.make("MOE_DTYPE_SIZE", params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4);
        jit.make("SUBGROUP_SIZE", info.arch >= gpu_arch::xe2 ? 32 : 16);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MoE3GemmSwigluPrefillMaskGen : public KernelGenerator {
public:
    // experts_info_start_idx holds cumulative end-offsets for all experts (OneDNN grouped memory descriptor),
    // and an extra row_lut output (inverse of tokens_per_expert) is written. int3_tiles: also writes the row tiles
    // of the u3 expert GEMMs (MoE3GemmInt3Gemm).
    explicit MoE3GemmSwigluPrefillMaskGen(bool int3_tiles = false)
        : KernelGenerator("moe_mask_gen", int3_tiles ? "grouped_mask_gen_int3" : "grouped_mask_gen"),
          m_int3_tiles(int3_tiles) {}

protected:
    bool m_int3_tiles;

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        for (const auto* name : {"INPUT0_TYPE", "OUTPUT_TYPE", "OPTIONAL_SHAPE_INFO_ARG"}) {
            jit.remove(name);
        }
        jit.make("INPUT0_TYPE", "int");   // topk_id
        jit.make("OUTPUT_TYPE", "int");   // tokens_per_expert
        jit.make("OUTPUT1_TYPE", "int");  // experts_info_start_idx
        jit.make("OUTPUT2_TYPE", "int");  // experts_id
        jit.make("OUTPUT3_TYPE", "int");  // tokens_lens_per_expert
        jit.make("OUTPUT4_TYPE", "int");  // num_actual_used_experts
        jit.make("ONEDNN_GROUPED_GEMM_USED", 1);
        jit.make("ROW_LUT_ENABLE", 1);
        jit.make("OUTPUT5_TYPE", "int");  // row_lut
        if (m_int3_tiles) {
            jit.make("INT3_TILES_ENABLE", 1);
            jit.make("TILE_ROWS", MoE3GemmInt3Gemm::TILE_ROWS);
        }

        const auto& config = desc->_config;
        jit.make("NUM_EXPERTS_PER_TOKEN", config.top_k);
        jit.make("SET_TOKEN_LEN", 1);
        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

size_t get_seq_len(const cldnn::layout& layout) {
    auto shape = layout.get_shape();
    size_t seq_len = static_cast<size_t>(shape[0]);
    if (shape.size() >= 3) {
        seq_len = static_cast<size_t>(shape[0] * shape[1]);
    }
    return seq_len;
}

size_t get_vec_size(ov::element::Type data_type) {
    size_t vec_size = 1;
    switch (data_type) {
    case ov::element::i8:
    case ov::element::u8:
        vec_size = 16;
        break;
    case ov::element::f16:
        vec_size = 8;
        break;
    case ov::element::f32:
    case ov::element::i32:
        vec_size = 4;
        break;
    case ov::element::i64:
        vec_size = 2;
        break;
    default:
        vec_size = 1;
        break;
    }
    return vec_size;
}

auto calc_thread_count(RuntimeParams& params, const size_t vector_size, const size_t hidden_size) {
    auto max_wgs = params.get_program().get_engine().get_device_info().max_work_group_size;
    const uint64_t threads_needed = (hidden_size + vector_size - 1) / vector_size;
    size_t local_threads_needed = std::min(threads_needed, max_wgs);
    size_t batches_per_thread = 1;
    size_t unaligned_elements = 0;

    if (threads_needed <= max_wgs) {
        batches_per_thread = 1;
        unaligned_elements = hidden_size % vector_size;
    } else {
        batches_per_thread = (threads_needed + max_wgs - 1) / max_wgs;
        auto new_block_size = batches_per_thread * vector_size;
        unaligned_elements = hidden_size % new_block_size;

        local_threads_needed = hidden_size / new_block_size;
        auto partialblock = (hidden_size % new_block_size != 0) ? 1 : 0;
        local_threads_needed += partialblock;
    }

    return std::tuple{local_threads_needed, batches_per_thread, unaligned_elements};
}
// Rows a gather copies into the expert-sorted order: the f16 hidden states, or with dynamic quantization the int8 hidden
// states and their per-group scales (MoE3GemmDynQuan)
enum class MoeGatherRows : uint8_t { hidden_states, dq_hidden_states, dq_hidden_states_scales };

class MoE3GemmSwigluPrefillGather : public KernelGenerator {
public:
    // aligned_input: the f16 hidden states start at a multiple of the vector size (see is_vector_aligned()). The
    // quantized rows and scales are always aligned: they move between internal buffers.
    explicit MoE3GemmSwigluPrefillGather(MoeGatherRows rows = MoeGatherRows::hidden_states, bool aligned_input = false)
        : KernelGenerator("moe_gather_ref", get_kernel_suffix(rows, aligned_input)),
          m_rows(rows),
          m_aligned_buffers(aligned_input || rows != MoeGatherRows::hidden_states) {}

    static const char* get_kernel_suffix(MoeGatherRows rows, bool aligned_input) {
        switch (rows) {
        case MoeGatherRows::dq_hidden_states:
            return "prefill_gather_i8";
        case MoeGatherRows::dq_hidden_states_scales:
            return "prefill_gather_scales";
        case MoeGatherRows::hidden_states:
            return aligned_input ? "prefill_gather_aligned" : "prefill_gather";
        }
        OPENVINO_THROW("Unexpected MoeGatherRows value: ", static_cast<int>(rows));
    }

    static ov::element::Type get_data_type(MoeGatherRows rows) {
        return rows == MoeGatherRows::dq_hidden_states ? ov::element::i8 : ov::element::f16;
    }

    // gate_up_group_size: the gate/up activation group the stage is built with, read only for the scale rows
    static size_t get_row_size(size_t hidden_size, MoeGatherRows rows, size_t gate_up_group_size) {
        if (rows == MoeGatherRows::dq_hidden_states_scales) {
            OPENVINO_ASSERT(gate_up_group_size != 0, "moe_3gemm_swiglu_opt: scale gather without an activation group");
            return hidden_size / gate_up_group_size;
        }
        return hidden_size;
    }

    // Whether the f16 hidden states in mem start at a multiple of the gather's vector size. A USM pointer may be a view
    // at any offset; an OpenCL sub-buffer must start at CL_DEVICE_MEM_BASE_ADDR_ALIGN, at least 128 bytes.
    static bool is_vector_aligned(const memory& mem) {
        const auto data_type = get_data_type(MoeGatherRows::hidden_states);
        const uintptr_t alignment = get_vec_size(data_type) * data_type.size();
        const auto type = mem.get_allocation_type();
        if (type == allocation_type::cl_mem) {
            return true;
        }
        return memory_capabilities::is_usm_type(type) && reinterpret_cast<uintptr_t>(mem.buffer_ptr()) % alignment == 0;
    }

protected:
    MoeGatherRows m_rows;
    bool m_aligned_buffers;

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        // These stages consume scratch buffers, not the primitive's input/output tensors.
        for (const auto* name : {"INPUT0_TYPE", "INPUT1_TYPE", "OUTPUT_TYPE", "OPTIONAL_SHAPE_INFO_ARG"}) {
            jit.remove(name);
        }
        const auto data_type = get_data_type(m_rows);
        const auto gate_up_group_size = MoE3GemmDynQuan::get_activation_group_size(params, MoE3GemmDynQuan::Projection::GATE_UP);
        const auto hidden_size = get_row_size(params.typed_desc<moe_3gemm_fused_compressed>()->_config.hidden_size, m_rows, gate_up_group_size);
        auto block_size = get_vec_size(data_type);
        auto [local_threads_count, batches_per_thread, unaligned_elements] = calc_thread_count(const_cast<RuntimeParams&>(params), block_size, hidden_size);

        jit.make("HIDDEN_SIZE", hidden_size);
        jit.make("VEC_BLK_SIZE", block_size);
        jit.make("BATCHES_PER_THREAD", batches_per_thread);
        jit.make("UNALIGNED_ELEMENTS", unaligned_elements);
        jit.make("ALIGNED_BUFFERS", m_aligned_buffers ? 1 : 0);

        const char* type_name = data_type == ov::element::i8 ? "char" : "half";
        jit.make("INPUT0_TYPE", type_name);
        jit.make("INPUT1_TYPE", "int");
        jit.make("OUTPUT_TYPE", type_name);
        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");
        jit.make("ONEDNN_GROUPED_GEMM_USED", 1);

        GPU_DEBUG_TRACE_DETAIL << "MoE3GemmSwigluPrefillGather::get_jit_constants():  hidden_size: " << hidden_size << ", block_size: " << block_size
                               << ", local_threads_count: " << local_threads_count << ", batches_per_thread: " << batches_per_thread
                               << ", unaligned_elements: " << unaligned_elements << std::endl;

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MoE3GemmSwigluPrefillSwiglu : public KernelGenerator {
public:
    MoE3GemmSwigluPrefillSwiglu() : KernelGenerator("moe_3gemm_swiglu_fuse", "prefill_swiglu") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        auto& engine = params.prog->get_engine();
        const auto& info = engine.get_device_info();

        jit.make("PREFILL_SWIGLU_ENABLE", 1);
        jit.make("SUBGROUP_SIZE", info.arch >= gpu_arch::xe2 ? 32 : 16);
        jit.make("INTERMEDIA_SIZE", desc->_config.inter_size);
        jit.make("MOE_DTYPE", "half");
        add_gate_activation_jit(jit, desc->_config.activation_type);
        jit.make("ONEDNN_GROUPED_GEMM_USED", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MoE3GemmSwigluPrefillScatterReduceRowLut : public KernelGenerator {
public:
    MoE3GemmSwigluPrefillScatterReduceRowLut() : KernelGenerator("moe_scatter_reduction_row_lut", "prefill_scatter_reduce") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        for (const auto* name : {"INPUT0_TYPE", "INPUT1_TYPE", "INPUT2_TYPE", "OUTPUT_TYPE", "OPTIONAL_SHAPE_INFO_ARG"}) {
            jit.remove(name);
        }
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();

        auto hidden_size = desc->_config.hidden_size;
        auto [local_threads_count, batches_per_thread, unaligned_elements] = calc_thread_count(const_cast<RuntimeParams&>(params), 4, hidden_size);

        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");
        jit.make("ACTIVE_EXPERTS", desc->_config.top_k);
        jit.make("HIDDEN_SIZE", hidden_size);
        jit.make("VEC_BLK_SIZE", 4);
        jit.make("BATCHES_PER_THREAD", batches_per_thread);

        jit.make("INPUT0_TYPE", "half");  // mlp_down output
        jit.make("INPUT1_TYPE", "half");  // experts router weights
        jit.make("INPUT2_TYPE", "int");   // gathered row index per (token, top_k)
        jit.make("OUTPUT_TYPE", "half");

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MoE3GemmSwigluScatter : public KernelGenerator {
public:
    MoE3GemmSwigluScatter() : KernelGenerator("moe_3gemm_swiglu_fuse", "index_add") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        jit.make("SCATTER_ENABLE", 1);
        jit.make("HIDDEN_SIZE", desc->_config.hidden_size);
        jit.make("MOE_DTYPE", params.get_input_layout(0).data_type == ov::element::f16 ? "half" : "float");
        jit.make("MOE_DTYPE_SIZE", params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

// Performance tuning parameters
#    define N_BLOCK      4
#    define SUBGROUP_NUM 8

size_t get_gemv_subgroup_size(const RuntimeParams& params) {
    return params.get_device_info().arch >= gpu_arch::xe2 ? 32 : 16;
}

// FAKE_GROUP_SIZE of moe_3gemm_swiglu_mlp.cl, the K-elements of one GEMV iteration. Groups smaller than 2 lanes' worth are
// split inside an iteration of 4 elements per lane, which keeps the weight block reads a full cache line wide, or 2 for
// sizes that are not multiples of that.
size_t get_gemv_iteration_size(const RuntimeParams& params) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t sg = get_gemv_subgroup_size(params);
    const size_t group_size = std::min(get_group_size(config, config.hidden_size), get_group_size(config, config.inter_size));
    if (group_size >= 2 * sg) {
        return std::min(group_size, size_t{128});
    }
    return config.hidden_size % (4 * sg) == 0 && config.inter_size % (4 * sg) == 0 ? 4 * sg : 2 * sg;
}

// Validate the shape for the batched GEMV kernels (moe_3gemm_swiglu_mlp.cl). The constraints come from the kernels,
// and they also keep the dispatch uniform (no non-uniform work-group).
void check_gemv_shape(const RuntimeParams& params) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t hidden_size = config.hidden_size;
    const size_t inter_size = config.inter_size;
    const size_t gate_up_group_size = get_group_size(config, hidden_size);
    const size_t down_group_size = get_group_size(config, inter_size);
    const size_t sg = get_gemv_subgroup_size(params);
    const size_t fake_gs = get_gemv_iteration_size(params);
    // A split iteration takes one group per SUBGROUP_SIZE K-elements
    const auto fits = [&](size_t group_size) {
        return group_size < fake_gs ? group_size == sg : group_size % fake_gs == 0;
    };

    // The kernels have block-read branches for ELEMS_PER_LANE 2, 4 and 8 only.
    OPENVINO_ASSERT(fake_gs % sg == 0 && one_of(fake_gs / sg, {size_t{2}, size_t{4}, size_t{8}}),
                    "MoE GEMV kernel does not support gate_up_group_size=",
                    gate_up_group_size,
                    ", down_group_size=",
                    down_group_size,
                    " on this hardware (SUBGROUP_SIZE=",
                    sg,
                    "): the iteration size ",
                    fake_gs,
                    " must be 2, 4 or 8 times SUBGROUP_SIZE.");
    // An iteration holds whole groups or lies within one, and K is a whole number of iterations.
    OPENVINO_ASSERT(fits(gate_up_group_size) && fits(down_group_size) && hidden_size % fake_gs == 0 && inter_size % fake_gs == 0,
                    "MoE GEMV kernel does not support hidden_size=",
                    hidden_size,
                    ", inter_size=",
                    inter_size,
                    ", gate_up_group_size=",
                    gate_up_group_size,
                    ", down_group_size=",
                    down_group_size,
                    ": the sizes must be multiples of the iteration size ",
                    fake_gs,
                    ", and smaller groups must be SUBGROUP_SIZE=",
                    sg,
                    ".");
    // Implied by the checks above (fake_gs >= 2 * SUBGROUP_SIZE >= 32). The batched GEMV dispatch
    // {.., SG, N / N_BLOCK} / {1, SG, SUBGROUP_NUM} is uniform only for N a multiple of N_BLOCK * SUBGROUP_NUM.
    constexpr size_t n_align = N_BLOCK * SUBGROUP_NUM;
    OPENVINO_ASSERT(hidden_size % n_align == 0 && inter_size % n_align == 0,
                    "MoE GEMV kernel requires hidden_size=",
                    hidden_size,
                    " and inter_size=",
                    inter_size,
                    " to be multiples of ",
                    n_align,
                    ".");
}

void add_common_consts(const RuntimeParams& params, JitConstants& jit, bool down = false) {
    auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
    const auto gate_up_group_size = get_group_size(desc->_config, desc->_config.hidden_size);
    const auto down_group_size = get_group_size(desc->_config, desc->_config.inter_size);

    GPU_DEBUG_TRACE_DETAIL << "[DEBUG] moe_3gemm_swiglu_opt: group_size=" << desc->_config.group_size << ", gate_up_group_size=" << gate_up_group_size
                           << ", down_group_size=" << down_group_size << std::endl;

    jit.make("MAX_TOPK", desc->_config.top_k);
    jit.make("EXPERT_NUM", desc->_config.num_expert);
    jit.make("HIDDEN_SIZE", desc->_config.hidden_size);
    jit.make("INTERMEDIATE_SIZE", desc->_config.inter_size);
    jit.make("N_BLOCK", N_BLOCK);
    jit.make("SUBGROUP_SIZE", get_gemv_subgroup_size(params));
    jit.make("FAKE_GROUP_SIZE", get_gemv_iteration_size(params));
    jit.make("SUBGROUP_NUM", SUBGROUP_NUM);
    jit.make("GATE_UP_GROUP_SIZE", gate_up_group_size);
    jit.make("DOWN_GROUP_SIZE", down_group_size);
    jit.make("MOE_DTYPE", params.get_input_layout(0).data_type == ov::element::f16 ? "half" : "float");
    jit.make("MOE_DTYPE_SIZE", params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4);
    const auto own_zp = down ? MOE3GemmInputIndex::ZP_2 : MOE3GemmInputIndex::ZP_0;
    jit.make("HAS_ZP", gemm_has_zp(desc->_config.has_zp, params.get_input_layout(static_cast<size_t>(own_zp))) ? 1 : 0);

    ov::element::Type weight_dt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0)).data_type;
    const auto own_weight_dt = params.get_input_layout(static_cast<size_t>(down ? MOE3GemmInputIndex::WEIGHT_2 : MOE3GemmInputIndex::WEIGHT_0)).data_type;
    bool is_signed_weight = (own_weight_dt == ov::element::i4 || own_weight_dt == ov::element::i8);
    jit.make("WEIGHT_IS_SIGNED", is_signed_weight ? 1 : 0);
    // auto scale_dt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::SCALE_0)).data_type;
    // auto zp_dt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::ZP_0)).data_type;
    if (weight_dt == ov::element::u4 || weight_dt == ov::element::i4) {
        jit.make("MOE_WEI_DT", "uchar");
        jit.make("MOE_SCALE_DT", "half");
        jit.make("MOE_ZP_DT", "uchar");
    } else if (weight_dt == ov::element::u8 || weight_dt == ov::element::i8) {
        jit.make("MOE_WEI_DT", "uchar");
        jit.make("MOE_SCALE_DT", "half");
        jit.make("MOE_ZP_DT", "uchar");
    } else if (weight_dt == ov::element::f16) {
        jit.make("MOE_WEI_DT", "half");
        jit.make("MOE_SCALE_DT", "half");  // not use
        jit.make("MOE_ZP_DT", "half");     // not use
    }

    // Per-GEMM weight dtype codes: gate, up and down may differ under NNCF mixed precision, and
    // each is decoded with its own. Codes: 0=u4/i4, 1=u8/i8, 2=f16.
    const auto moe_weight_code = [](ov::element::Type dt) -> int {
        if (dt == ov::element::u4 || dt == ov::element::i4) {
            return 0;
        }
        if (dt == ov::element::f16) {
            return 2;
        }
        return 1;  // u8/i8 (byte) path
    };
    const auto gate_wdt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0)).data_type;
    const auto up_wdt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_1)).data_type;
    const auto down_wdt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_2)).data_type;
    jit.make("GATE_WEIGHT_DT", moe_weight_code(gate_wdt));
    jit.make("UP_WEIGHT_DT", moe_weight_code(up_wdt));
    jit.make("DOWN_WEIGHT_DT", moe_weight_code(down_wdt));

    // Zero points are packed only when they are 4-bit themselves: GGUF Q4_1/Q4_K pair u4 weights with u8 zero points.
    const auto zp_int4 = [&](MOE3GemmInputIndex zp_idx) {
        const auto& zp_layout = params.get_input_layout(static_cast<size_t>(zp_idx));
        if (!gemm_has_zp(desc->_config.has_zp, zp_layout)) {
            return false;
        }
        const auto zp_dt = zp_layout.data_type;
        return zp_dt == ov::element::u4 || zp_dt == ov::element::i4;
    };
    jit.make("GATE_ZP_INT4", zp_int4(MOE3GemmInputIndex::ZP_0) ? 1 : 0);
    jit.make("UP_ZP_INT4", zp_int4(MOE3GemmInputIndex::ZP_1) ? 1 : 0);
    jit.make("DOWN_ZP_INT4", zp_int4(MOE3GemmInputIndex::ZP_2) ? 1 : 0);
}

class MoE3GemmSwigluMLPGateUp : public KernelGenerator {
public:
    MoE3GemmSwigluMLPGateUp(bool disable_shared_experts = false, bool pair_mask = false)
        : KernelGenerator("moe_3gemm_swiglu_mlp", "gate_up"),
          _disable_shared_experts(disable_shared_experts),
          _pair_mask(pair_mask) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        add_common_consts(params, jit);
        jit.make("GATE_UP_ENABLE", 1);
        jit.make("LES_PAIR_MASK", _pair_mask ? 1 : 0);
        add_gate_activation_jit(jit, desc->_config.activation_type);
        if (!_disable_shared_experts && desc->_config.num_shared_expert > 0 &&
            params.input_layouts.size() > static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT)) {
            jit.make("SHARED_EXPERT_ENABLE", 1);
        } else {
            jit.make("SHARED_EXPERT_ENABLE", 0);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }

private:
    bool _disable_shared_experts;
    bool _pair_mask;
};

class MoE3GemmSwigluMLPDown : public KernelGenerator {
public:
    MoE3GemmSwigluMLPDown(bool disable_shared_experts = false, bool pair_mask = false)
        : KernelGenerator("moe_3gemm_swiglu_mlp", "down"),
          _disable_shared_experts(disable_shared_experts),
          _pair_mask(pair_mask) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        add_common_consts(params, jit, true);
        jit.make("DOWN_ENABLE", 1);
        jit.make("LES_PAIR_MASK", _pair_mask ? 1 : 0);
        if (!_disable_shared_experts && desc->_config.num_shared_expert > 0 &&
            params.input_layouts.size() > static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT)) {
            jit.make("SHARED_EXPERT_ENABLE", 1);
        } else {
            jit.make("SHARED_EXPERT_ENABLE", 0);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }

private:
    bool _disable_shared_experts;
    bool _pair_mask;
};

class MoE3GemmSwigluMLPReduce : public KernelGenerator {
public:
    MoE3GemmSwigluMLPReduce(bool disable_shared_experts = false, bool expert_order = false)
        : KernelGenerator("moe_3gemm_swiglu_mlp", "reduce"),
          _disable_shared_experts(disable_shared_experts),
          _expert_order(expert_order) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        add_common_consts(params, jit);
        jit.make("REDUCE_ENABLE", 1);
        jit.make("LES_EXPERT_ORDER", _expert_order ? 1 : 0);
        if (!_disable_shared_experts && desc->_config.num_shared_expert > 0 &&
            params.input_layouts.size() > static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT)) {
            jit.make("SHARED_EXPERT_ENABLE", 1);
        } else {
            jit.make("SHARED_EXPERT_ENABLE", 0);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }

private:
    bool _disable_shared_experts;
    bool _expert_order;
};

dnnl::memory convert2dnnl(const memory::ptr& ptr, const std::vector<int64_t>& dim, dnnl::memory::format_tag tag, int64_t offset = 0) {
    OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("convert2dnnl"));
    return ptr->get_onednn_memory(dnnl::memory::desc(dnnl::memory::dims(dim), convert_data_type(ptr->get_layout().data_type), tag), offset);
}

// Returns the byte count for `element_count` elements of the given layout's data type.
// Handles sub-byte types (u4/i4) that pack two elements per byte.
int64_t get_bytes_count(int64_t element_count, const cldnn::layout& layout) {
    return static_cast<int64_t>(ov::element::Type(layout.data_type).bitwidth()) * element_count / 8;
}

// A zero point shared by all the experts is not sliced per expert
dnnl::memory convert_zp2dnnl(const memory::ptr& zp, int64_t groups, int64_t oc, int64_t expert_slot) {
    if (zp->get_layout().count() == 1) {
        return convert2dnnl(zp, {1}, dnnl::memory::format_tag::a);
    }
    return convert2dnnl(zp, {groups, oc}, dnnl::memory::format_tag::ab, expert_slot * get_bytes_count(groups * oc, zp->get_layout()));
}

// A single zero point shared by all the experts, as a OneDNN host scalar
dnnl::memory make_host_scalar_zp(const memory::ptr& zp_mem, cldnn::stream& stream) {
    const auto dt = zp_mem->get_layout().data_type;
    OPENVINO_ASSERT(one_of(dt, {data_types::u8, data_types::i8}), "moe_3gemm: unsupported host scalar zero point type ", dt);
    cldnn::mem_lock<uint8_t, mem_lock_type::read> lock(zp_mem, stream);
    const auto md = dnnl::memory::desc::host_scalar(convert_data_type(dt));
    return dt == data_types::u8 ? dnnl::memory(md, lock[0]) : dnnl::memory(md, static_cast<int8_t>(lock[0]));
}

class moe_3gemm_swiglu_opt_impl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::MoE3GemmSwigluImpl)

    // Routing/expert selection is read back to the host (topk_ids, expert masks)
    bool supports_replay() const override {
        return false;
    }

    Stage::Ptr gather = make_stage<MoE3GemmSwigluGather>();
    Stage::Ptr scatter = make_stage<MoE3GemmSwigluScatter>();
    Stage::Ptr mlp_gate_up = make_stage<MoE3GemmSwigluMLPGateUp>();
    Stage::Ptr mlp_down = make_stage<MoE3GemmSwigluMLPDown>();
    Stage::Ptr mlp_gate_up_masked = make_stage<MoE3GemmSwigluMLPGateUp>(false, true);
    Stage::Ptr mlp_down_masked = make_stage<MoE3GemmSwigluMLPDown>(false, true);
    Stage::Ptr mlp_reduce = make_stage<MoE3GemmSwigluMLPReduce>();
    Stage::Ptr mlp_reduce_expert_order = make_stage<MoE3GemmSwigluMLPReduce>(false, true);

    // Grouped GEMM path
    Stage::Ptr grouped_gemm_prefill_gather = make_stage<MoE3GemmSwigluPrefillGather>();
    Stage::Ptr grouped_gemm_prefill_gather_aligned = make_stage<MoE3GemmSwigluPrefillGather>(MoeGatherRows::hidden_states, /*aligned_input=*/true);
    Stage::Ptr grouped_gemm_prefill_swiglu = make_stage<MoE3GemmSwigluPrefillSwiglu>();
    Stage::Ptr prefill_scatter_reduce_row_lut = make_stage<MoE3GemmSwigluPrefillScatterReduceRowLut>();
    // Single-token decode of weights without a batched GEMV kernel (u3 outside MoE3GemmInt3Gemv::is_supported) goes through grouped GEMM.
    // The CPU mask gen would cost a host sync on topk in every MoE layer (~1 ms/token on Qwen3.6-35B-A3B int3). For one token
    // the max rows per expert (the grouped GEMM dispatch hint) is known to be 1, so the masks can be built on the GPU instead.
    Stage::Ptr grouped_gemm_mask_gen = make_stage<MoE3GemmSwigluPrefillMaskGen>();
    // The same with the row tiles of the u3 expert GEMMs
    Stage::Ptr int3_grouped_gemm_mask_gen = make_stage<MoE3GemmSwigluPrefillMaskGen>(/*int3_tiles=*/true);
    // u3 decode on the moe_3gemm_int3 batched GEMV
    Stage::Ptr int3_gemv_gate_up = make_stage<MoE3GemmInt3Gemv>(MoE3GemmInt3Gemv::Projection::GATE_UP);
    Stage::Ptr int3_gemv_down = make_stage<MoE3GemmInt3Gemv>(MoE3GemmInt3Gemv::Projection::DOWN);
    // Dynamic quantization of the grouped GEMM path activations, and the u3 expert GEMMs on them
    Stage::Ptr dyn_quan_quantize_gate_up = make_stage<MoE3GemmDynQuanQuantize>(MoE3GemmDynQuan::Projection::GATE_UP);
    Stage::Ptr dyn_quan_quantize_down = make_stage<MoE3GemmDynQuanQuantize>(MoE3GemmDynQuan::Projection::DOWN);
    Stage::Ptr dyn_quan_gather_hidden_states = make_stage<MoE3GemmSwigluPrefillGather>(MoeGatherRows::dq_hidden_states);
    Stage::Ptr dyn_quan_gather_hidden_states_scales = make_stage<MoE3GemmSwigluPrefillGather>(MoeGatherRows::dq_hidden_states_scales);
    Stage::Ptr int3_up = make_stage<MoE3GemmInt3Gemm>(MoE3GemmInt3Gemm::Projection::GATE_UP);
    Stage::Ptr int3_gate = make_stage<MoE3GemmInt3Gemm>(MoE3GemmInt3Gemm::Projection::GATE_UP, /*gate=*/true);
    Stage::Ptr int3_down = make_stage<MoE3GemmInt3Gemm>(MoE3GemmInt3Gemm::Projection::DOWN);

    struct dnnl_weights {
        dnnl::memory weight;
        dnnl::memory scale;
        dnnl::memory zp;
        int ic, oc, ic_group_size;
    };

    // expert_mask result in cpu side
    struct expert_mask_cpu {
        std::vector<int8_t> pred_flag;
        // shape: [expert_num, batch_no]
        std::vector<std::vector<int>> batch;
        // shape: [expert_num, topk_no]
        std::vector<std::vector<int>> topk;
    };

    // store expert_mask for gpu kernel
    struct expert_mask_gpu {
        memory::ptr batch;
        memory::ptr topk;
    };

    struct moe_fusion_weights_base_addr {
        memory::ptr weight[3];  // gate/up/down weights, experts fusion
        memory::ptr scale[3];
        memory::ptr zp[3];
        memory::ptr bias[3];

        // Shared expert: Gate, Up, Down, ScalarGate
        memory::ptr shared_weight[4];
        memory::ptr shared_scale[4];
        memory::ptr shared_zp[4];
    } moe_fusion_weights;

    struct scratch_buffers {
        // softmax+topk
        memory::ptr topk_id;
        memory::ptr topk_weights;

        // fast single batch: scratch.up = up(x) * silu(gate(x))
        //                    scratch.y = down(scratch.up) * routing_weights
        memory::ptr up;
        memory::ptr y;
        // onednn: scratch.x, scratch.routing_weights = gather(x, ...)
        //         scratch.up = up(scratch.x)
        //         scratch.gate = gate(scratch.x) * scratch.up
        //         scratch.y = down(scratch.gate) * routing_weights
        memory::ptr x;
        memory::ptr routing_weights;
        memory::ptr gate;
        // buffers for batch and topk from cpu, each expert has one
        std::vector<expert_mask_gpu> expert_masks;

        moe_fusion_weights_base_addr moe_fusion_wei_addr;
        memory::ptr input_routing_weights;
        memory::ptr input_router_topk_idx;
        memory::ptr _expert_index_buffer;
    };

    std::vector<std::vector<dnnl_weights>> _dnnl_weights;
    int _hidden_size;
    int _intermediate_size;
    int _shared_intermediate_size;
    int _gate_up_group_size;
    int _down_group_size;
#    ifdef OV_GPU_WITH_OCL_RT
    std::shared_ptr<moe::LookaheadContext> _lookahead;
#    endif
    std::shared_ptr<IExpertWeightProvider> _weight_provider;
    // OTD slot ids read by kernels that are still in flight when execute() returns,
    // so the buffer must outlive the per-call scratch_buffers.
    memory::ptr _expert_index_buffer;
#    ifdef OV_GPU_WITH_OCL_RT
    moe::LookaheadContext* _les_owner = nullptr;
    struct LesDecodeMetadata {
        std::vector<memory::ptr> buffers;
        event::ptr last_use;
    };
    std::array<LesDecodeMetadata, 2> _les_decode_metadata;
    size_t _next_les_decode_metadata = 0;
#    endif

    // --- OTD helper methods (used when _weight_provider->is_offloaded()) ---

    static RoutedWeightViews get_routed_inputs(const typed_primitive_inst<moe_3gemm_fused_compressed>& instance) {
        RoutedWeightViews inputs;
        for (size_t i = 0; i < 3; i++) {
            const auto weight_input = static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0) + 3 * i;
            inputs.weight[i] = instance.input_memory_ptr(weight_input);
            inputs.scale[i] = instance.input_memory_ptr(weight_input + 1);
            inputs.zp[i] = instance.input_memory_ptr(weight_input + 2);
        }
        return inputs;
    }

    // Weights: the partially uploaded constants bound at the first execution. Scales / zero points: the internal slot buffers,
    // none for one shared by all the experts. Read per execution, the engine may re-allocate an internal buffer.
    static RoutedWeightViews get_slot_views(const typed_primitive_inst<moe_3gemm_fused_compressed>& instance) {
        const auto& intermediates = instance.get_intermediates_memories();
        OPENVINO_ASSERT(intermediates.size() >= MOE_INTERNAL_BUFFER_OTD_END, "OTD: the slot buffers of ", instance.id(), " are not allocated");
        const auto num_expert = static_cast<size_t>(instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config.num_expert);
        const auto& w = instance._weights;
        const auto per_expert = [&](size_t input) {
            const auto& mem = instance.input_memory_ptr(input);
            return mem && is_per_expert(mem->get_layout(), num_expert);
        };
        RoutedWeightViews slots;
        slots.weight[0] = w.gate_w;
        slots.weight[1] = w.up_w;
        slots.weight[2] = w.down_w;
        for (size_t i = 0; i < 3; i++) {
            const auto scale_input = static_cast<size_t>(MOE3GemmInputIndex::SCALE_0) + 3 * i;
            if (per_expert(scale_input)) {
                slots.scale[i] = intermediates[MOE_INTERNAL_BUFFER_OTD_SCALE_SLOTS + i];
            }
            if (per_expert(scale_input + 1)) {
                slots.zp[i] = intermediates[MOE_INTERNAL_BUFFER_OTD_ZP_SLOTS + i];
            }
        }
        return slots;
    }

    static void set_otd_weight_pointers(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, scratch_buffers& scratch) {
        OPENVINO_ASSERT(instance._weights.gate_w,
                        "MoE offload (OFFLOAD_RATIO) supports a single stream only: the expert slots of ",
                        instance.id(),
                        " are bound to another network");
        const auto inputs = get_routed_inputs(instance);
        const auto slots = get_slot_views(instance);
        for (size_t i = 0; i < 3; i++) {
            scratch.moe_fusion_wei_addr.weight[i] = slots.weight[i];
            scratch.moe_fusion_wei_addr.scale[i] = slots.scale[i] ? slots.scale[i] : inputs.scale[i];
            scratch.moe_fusion_wei_addr.zp[i] = slots.zp[i] ? slots.zp[i] : inputs.zp[i];
        }
    }

    size_t resident_slot_count() const {
        return _weight_provider->resident_capacity();
    }

    // --- Inline composition methods (replace virtual hooks) ---

    void bind_weights_on_first_exec(typed_primitive_inst<moe_3gemm_fused_compressed>& instance) {
        if (!_weight_provider->is_offloaded()) {
            return;
        }
        if (!_weight_provider->is_bound()) {
            auto bind = [&](MOE3GemmInputIndex index) {
                return instance.input_memory_ptr(static_cast<size_t>(index));
            };
            instance._weights.gate_w = bind(MOE3GemmInputIndex::WEIGHT_0);
            instance._weights.gate_z = bind(MOE3GemmInputIndex::ZP_0);
            instance._weights.gate_s = bind(MOE3GemmInputIndex::SCALE_0);
            instance._weights.up_w = bind(MOE3GemmInputIndex::WEIGHT_1);
            instance._weights.up_z = bind(MOE3GemmInputIndex::ZP_1);
            instance._weights.up_s = bind(MOE3GemmInputIndex::SCALE_1);
            instance._weights.down_w = bind(MOE3GemmInputIndex::WEIGHT_2);
            instance._weights.down_z = bind(MOE3GemmInputIndex::ZP_2);
            instance._weights.down_s = bind(MOE3GemmInputIndex::SCALE_2);
            _weight_provider->bind(instance._weights);
        }
    }

    void prepare_weight_pointers(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, scratch_buffers& scratch) {
        if (_weight_provider->is_offloaded()) {
            _weight_provider->configure_routed_views(get_routed_inputs(instance), get_slot_views(instance));
            set_otd_weight_pointers(instance, scratch);
        } else {
            scratch.moe_fusion_wei_addr.weight[0] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0));
            scratch.moe_fusion_wei_addr.scale[0] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SCALE_0));
            scratch.moe_fusion_wei_addr.zp[0] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::ZP_0));
            scratch.moe_fusion_wei_addr.weight[1] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_1));
            scratch.moe_fusion_wei_addr.scale[1] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SCALE_1));
            scratch.moe_fusion_wei_addr.zp[1] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::ZP_1));
            scratch.moe_fusion_wei_addr.weight[2] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_2));
            scratch.moe_fusion_wei_addr.scale[2] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SCALE_2));
            scratch.moe_fusion_wei_addr.zp[2] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::ZP_2));
        }

        // Shared expert weight pointers (indices 12-21)
        if (instance.dependencies().size() > static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT)) {
            scratch.moe_fusion_wei_addr.shared_weight[0] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT));
            scratch.moe_fusion_wei_addr.shared_scale[0] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_SCALE));
            scratch.moe_fusion_wei_addr.shared_zp[0] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_ZP));
            scratch.moe_fusion_wei_addr.shared_weight[1] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_UP_WEIGHT));
            scratch.moe_fusion_wei_addr.shared_scale[1] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_UP_SCALE));
            scratch.moe_fusion_wei_addr.shared_zp[1] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_UP_ZP));
            scratch.moe_fusion_wei_addr.shared_weight[2] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_DOWN_WEIGHT));
            scratch.moe_fusion_wei_addr.shared_scale[2] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_DOWN_SCALE));
            scratch.moe_fusion_wei_addr.shared_zp[2] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_DOWN_ZP));
            scratch.moe_fusion_wei_addr.shared_weight[3] = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_GATE_WEIGHT));
        }
    }

    void on_before_batched_gemv(cldnn::stream& stream,
                                typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                scratch_buffers& scratch,
                                size_t topk_count,
                                bool& needs_fallback) {
        if (!_weight_provider->is_offloaded()) {
            needs_fallback = false;
            return;
        }
        stream.finish();

        std::vector<uint32_t> expert_ids(topk_count);
        scratch.topk_id->copy_to(stream, expert_ids.data(), 0, 0, topk_count * sizeof(uint32_t), true);

        auto lease = _weight_provider->try_acquire_simultaneous(expert_ids, get_routed_inputs(instance), get_slot_views(instance), stream);
        if (!lease) {
            const auto* trace = std::getenv("MOE_LES_WAVE_TRACE");
            if (trace && std::string_view(trace) == "1") {
                std::ostringstream message;
                message << "LES_BATCHED_FALLBACK layer=" << instance.id() << " pairs=" << topk_count << '\n';
                std::cerr << message.str();
            }
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->batched_fallbacks.fetch_add(1, std::memory_order_relaxed);
            }
            needs_fallback = true;
            return;
        }

        // Write remapped slot IDs to GPU buffer
        auto& engine = instance.get_network().get_engine();
        const size_t topk_bytes = topk_count * sizeof(uint32_t);
        if (!_expert_index_buffer || _expert_index_buffer->size() < topk_bytes) {
            auto layout = cldnn::layout({1, 1, 1, static_cast<ov::Dimension::value_type>(topk_bytes)}, ov::element::i8, cldnn::format::bfyx);
            _expert_index_buffer = engine.allocate_memory(layout, allocation_type::usm_host, false);
        }
        std::vector<uint32_t> slots_u32(lease->size());
        for (size_t i = 0; i < lease->size(); i++) {
            slots_u32[i] = static_cast<uint32_t>((*lease)[i]);
        }
        _expert_index_buffer->copy_from(stream, slots_u32.data(), 0, 0, topk_bytes, true);
        scratch._expert_index_buffer = _expert_index_buffer;

        set_otd_weight_pointers(instance, scratch);
        needs_fallback = false;
    }

    void on_before_prefill(cldnn::stream& stream,
                           typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                           scratch_buffers& scratch,
                           memory::ptr& batch_mem_ptr,
                           size_t topk_count,
                           bool& needs_fallback) {
        if (!_weight_provider->is_offloaded()) {
            needs_fallback = false;
            return;
        }

        std::vector<uint32_t> expert_ids(topk_count);
        batch_mem_ptr->copy_to(stream, expert_ids.data(), 0, 0, topk_count * sizeof(uint32_t), true);

        auto lease = _weight_provider->try_acquire_simultaneous(expert_ids, get_routed_inputs(instance), get_slot_views(instance), stream);
        if (!lease) {
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->grouped_fallbacks.fetch_add(1, std::memory_order_relaxed);
            }
            needs_fallback = true;
            return;
        }

        // Write remapped slot IDs to GPU buffer
        auto& engine = instance.get_network().get_engine();
        const size_t topk_bytes = topk_count * sizeof(uint32_t);
        if (!_expert_index_buffer || _expert_index_buffer->size() < topk_bytes) {
            auto layout = cldnn::layout({1, 1, 1, static_cast<ov::Dimension::value_type>(topk_bytes)}, ov::element::i8, cldnn::format::bfyx);
            _expert_index_buffer = engine.allocate_memory(layout, allocation_type::usm_host, false);
        }
        std::vector<uint32_t> slots_u32(lease->size());
        for (size_t i = 0; i < lease->size(); i++) {
            slots_u32[i] = static_cast<uint32_t>((*lease)[i]);
        }
        _expert_index_buffer->copy_from(stream, slots_u32.data(), 0, 0, topk_bytes, true);
        batch_mem_ptr = _expert_index_buffer;
        needs_fallback = false;
    }

    bool on_load_expert_weights(size_t expert_no,
                                typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                const moe_fusion_weights_base_addr& addr,
                                dnnl::stream& dnn_stream) {
        if (!_weight_provider->is_offloaded()) {
            return false;
        }

        dnn_stream.wait();

        auto& stream = instance.get_network().get_stream();
        auto lru_expert_no = static_cast<int64_t>(
            _weight_provider->acquire_one(static_cast<uint32_t>(expert_no), get_routed_inputs(instance), get_slot_views(instance), stream));
        bind_expert_slot(expert_no, lru_expert_no, instance, addr);
        return true;
    }

    void bind_expert_slot(size_t expert_no,
                          int64_t lru_expert_no,
                          typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                          const moe_fusion_weights_base_addr& addr) {
        auto& dnnl_weights = _dnnl_weights[expert_no];
        const bool config_has_zp = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config.has_zp;

#    define CONVERT_DNNL_OTD(i)                                                                                                                       \
        int64_t wei_offset##i = lru_expert_no * get_bytes_count(dnnl_weights[i].ic * dnnl_weights[i].oc, addr.weight[i]->get_layout());               \
        int64_t scale_offset##i =                                                                                                                     \
            lru_expert_no * get_bytes_count(dnnl_weights[i].ic * dnnl_weights[i].oc / dnnl_weights[i].ic_group_size, addr.scale[i]->get_layout());    \
        dnnl_weights[i].weight = convert2dnnl(addr.weight[i], {dnnl_weights[i].ic, dnnl_weights[i].oc}, dnnl::memory::format_tag::ba, wei_offset##i); \
        dnnl_weights[i].scale = convert2dnnl(addr.scale[i],                                                                                           \
                                             {dnnl_weights[i].ic / dnnl_weights[i].ic_group_size, dnnl_weights[i].oc},                                \
                                             dnnl::memory::format_tag::ab,                                                                            \
                                             scale_offset##i);                                                                                        \
        if (gemm_has_zp(config_has_zp, addr.zp[i]->get_layout())) {                                                                                   \
            dnnl_weights[i].zp = convert_zp2dnnl(addr.zp[i], dnnl_weights[i].ic / dnnl_weights[i].ic_group_size, dnnl_weights[i].oc, lru_expert_no);  \
        }
        CONVERT_DNNL_OTD(0)
        CONVERT_DNNL_OTD(1)
        CONVERT_DNNL_OTD(2)
#    undef CONVERT_DNNL_OTD
    }

    int get_num_grouped_experts(int num_total_experts) {
        return _weight_provider->is_offloaded() ? static_cast<int>(resident_slot_count()) : num_total_experts;
    }

    bool build_grouped_mask_otd(cldnn::stream& stream,
                                typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                scratch_buffers& scratch,
                                memory::ptr& batch_mem_ptr,
                                size_t token_num,
                                int max_topk,
                                int num_grouped_experts,
                                std::vector<int32_t>& tokens_per_expert_cpu,
                                std::vector<int32_t>& tokens_lens_per_expert_cpu,
                                std::vector<int32_t>& grouped_offsets_cpu,
                                std::vector<int32_t>& row_lut_cpu,
                                int& num_actually_used_experts,
                                const std::vector<cldnn::event::ptr>& events) {
        if (!_weight_provider->is_offloaded()) {
            return false;
        }

        stream.finish();  // ensure routing kernel has written topk_ids

        size_t topk_count = token_num * max_topk;
        std::vector<uint32_t> raw_topk_ids(topk_count);
        batch_mem_ptr->copy_to(stream, raw_topk_ids.data(), 0, 0, topk_count * sizeof(uint32_t), true);

        // Use lease API for capacity-safe simultaneous acquisition.
        // If unique experts exceed resident capacity, returns nullopt → caller falls back.
        auto lease = _weight_provider->try_acquire_simultaneous(raw_topk_ids, get_routed_inputs(instance), get_slot_views(instance), stream);
        if (!lease) {
            GPU_DEBUG_TRACE_DETAIL << "exec_grouped_gemm_cpu_mask_gen OTD: unique experts exceed resident_slots=" << resident_slot_count()
                                   << ", falling back to per-expert onednn loop" << std::endl;
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->grouped_fallbacks.fetch_add(1, std::memory_order_relaxed);
            }
            return false;  // Caller checks is_offloaded() to distinguish from non-OTD
        }

        // Remap using lease slots
        std::vector<uint32_t> remapped(topk_count);
        for (size_t i = 0; i < topk_count; i++) {
            remapped[i] = static_cast<uint32_t>((*lease)[i]);
        }

        // Build per-slot token lists sorted by LRU slot index.
        // slot_topk keeps the flat (token, k) index so row_lut can be filled below.
        std::vector<std::vector<int32_t>> slot_tokens(num_grouped_experts);
        std::vector<std::vector<int32_t>> slot_topk(num_grouped_experts);
        for (size_t i = 0; i < topk_count; i++) {
            int32_t slot = static_cast<int32_t>(remapped[i]);
            int32_t token_idx = static_cast<int32_t>(i / max_topk);
            slot_tokens[slot].push_back(token_idx);
            slot_topk[slot].push_back(static_cast<int32_t>(i));
        }

        // Build grouped_offsets and tokens_per_expert sorted by slot
        int tokens_iter = 0;
        int experts_iter = 0;
        int32_t running_offset = 0;
        for (int s = 0; s < num_grouped_experts; s++) {
            auto n = static_cast<int32_t>(slot_tokens[s].size());
            running_offset += n;
            grouped_offsets_cpu[s] = running_offset;
            if (n > 0) {
                tokens_lens_per_expert_cpu[experts_iter] = n;
                ++experts_iter;
                ++num_actually_used_experts;
                for (size_t j = 0; j < slot_tokens[s].size(); j++) {
                    row_lut_cpu[slot_topk[s][j]] = tokens_iter;
                    tokens_per_expert_cpu[tokens_iter++] = slot_tokens[s][j];
                }
            }
        }

        set_otd_weight_pointers(instance, scratch);
        return true;
    }

    void on_after_grouped_gemm(cldnn::stream& stream) {
        if (_weight_provider->is_offloaded()) {
            stream.get_onednn_stream().wait();
        }
    }

    void on_after_exec_sync(cldnn::stream& stream) {
        if (_weight_provider->is_offloaded()) {
            stream.finish();
        }
    }

    bool should_pre_zero_output() {
        // OTD may fallback to exec_per_expert_onednn_linear which accumulates via index_add
        return !is_grouped_gemm(prefill_impl) || _weight_provider->is_offloaded();
    }

    bool should_validate_dnnl_weights() {
        // OTD doesn't validate at init time because weights aren't bound yet
        return !_weight_provider->is_offloaded();
    }

    void on_before_grouped_gather(cldnn::stream& stream) {
        if (_weight_provider->is_offloaded()) {
            stream.finish();
        }
    }
    ov::op::internal::MOE::Activation_type _activation_type = ov::op::internal::MOE::Activation_type::SWIGLU;

    bool _has_shared_expert = false;
    // Shared expert primitives
    std::shared_ptr<onednn_linear> _shared_gate_proj;
    std::shared_ptr<onednn_linear> _shared_up_proj;
    std::shared_ptr<onednn_linear> _shared_down_proj;
    std::shared_ptr<onednn_linear> _shared_gate_gate_proj;  // The scalar gate for shared expert

    // Instance-specific flags (not static to avoid race conditions)
    // Set by config: build the routing masks on the GPU for prefill, overriding the per-impl heuristic
    bool force_gpu_mask_gen_prefill = false;
    // Weights without a batched GEMV OCL kernel run decode through OneDNN grouped GEMM instead
    MoeGemmImpl decode_impl = MoeGemmImpl::batched_gemv;  // token_num <= batched_gemv_threshold
    MoeGemmImpl prefill_impl = MoeGemmImpl::per_expert_onednn;
    size_t batched_gemv_threshold = 32;
    // Whether the OneDNN grouped matmuls may run on dynamically quantized activations (is_onednn_dyn_quan_supported()),
    // which they do above dyn_quan_threshold tokens
    bool onednn_dyn_quan = false;
    // Token count (<=) up to which the grouped GEMM path stays on f16 activations: int3_grouped_gemm falls back to the
    // OneDNN grouped_gemm there, and the OneDNN grouped matmuls don't quantize
    size_t dyn_quan_threshold = 0;
    // Output columns per subgroup of the u3 batched GEMV, per MoE3GemmInt3Gemv::Projection
    std::array<size_t, 2> int3_gemv_nbs{};
    // Activation group size per MoE3GemmDynQuan::Projection, which depends on the compile-time config; set when an
    // impl runs on dynamically quantized activations
    std::array<size_t, 2> dyn_quan_group_sizes{};

    // Quantization groups per row of the projection's input
    size_t dyn_quan_groups(MoE3GemmDynQuan::Projection proj) const {
        const bool down = proj == MoE3GemmDynQuan::Projection::DOWN;
        return static_cast<size_t>(down ? _intermediate_size : _hidden_size) / dyn_quan_group_sizes[static_cast<size_t>(proj)];
    }

    // Whether the grouped GEMM path quantizes its activations (MoE3GemmDynQuan) for some token count
    bool uses_dyn_quan() const {
        return uses_int3_gemm() || onednn_dyn_quan;
    }

    // Whether a call with token_num tokens on impl quantizes its activations
    bool uses_dyn_quan(MoeGemmImpl impl, size_t token_num) const {
        return impl == MoeGemmImpl::int3_grouped_gemm || (impl == MoeGemmImpl::grouped_gemm && onednn_dyn_quan && token_num > dyn_quan_threshold);
    }

    // Whether the grouped GEMM path runs the u3 GEMMs of MoE3GemmInt3Gemm in prefill or decode
    bool uses_int3_gemm() const {
        return prefill_impl == MoeGemmImpl::int3_grouped_gemm || decode_impl == MoeGemmImpl::int3_grouped_gemm;
    }

    MoeGemmImpl select_impl(size_t token_num) const {
        const auto impl = token_num <= batched_gemv_threshold ? decode_impl : prefill_impl;
        if (impl == MoeGemmImpl::int3_grouped_gemm && token_num <= dyn_quan_threshold) {
            return MoeGemmImpl::grouped_gemm;
        }
        return impl;
    }

    // Whether the routing masks are built on the GPU (no host wait on topk) or on the host.
    bool should_use_gpu_mask_gen(MoeGemmImpl impl, size_t token_num) const {
        switch (impl) {
        case MoeGemmImpl::grouped_gemm:
        case MoeGemmImpl::int3_grouped_gemm:
            // OTD computes the expert lease on the host
            if (_weight_provider->is_offloaded()) {
                return false;
            }
            // GPU mask gen avoids the host sync on topk, but the host never sees the real max rows per expert, which the
            // grouped GEMM needs as a dispatch hint, so token_num is used instead. That is exact for one token
            // but oversizes the dispatch for more (25-token prefill: 452 vs 290 ms on Qwen3.6-35B-A3B int3).
            return force_gpu_mask_gen_prefill || token_num == 1;
        default:
            return false;
        }
    }

    // Whether the grouped GEMM GPU mask gen stage and its per-expert buffers are needed
    bool needs_grouped_gpu_mask_gen() const {
        return is_grouped_gemm(decode_impl) || (is_grouped_gemm(prefill_impl) && force_gpu_mask_gen_prefill);
    }

    // Resident single-token decode on the batched GEMV path uses none of the gather/scatter scratch buffers
    bool needs_gather_scratch(size_t token_num) const {
        return token_num > 1 || is_grouped_gemm(decode_impl) || (token_num == 1 && _weight_provider->is_offloaded());
    }

    static bool is_batched_gemv_supported(data_types weight_dt) {
        return one_of(weight_dt, {data_types::u4, data_types::i4, data_types::u8, data_types::i8, data_types::f16});
    }

    // OneDNN s8 activations lose to f16 below this token count (few rows per expert)
    static constexpr size_t onednn_dyn_quan_default_threshold = 256;

    // 8-bit weights with a zero point would need activation group sums, which the grouped matmul can't take
    static bool is_onednn_dyn_quan_supported(const RuntimeParams& params) {
        const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
        const auto& info = params.get_device_info();
        if (info.arch < gpu_arch::xe2 || !info.supports_immad || !MoE3GemmDynQuan::is_supported(params)) {
            return false;
        }
        static constexpr std::array weights = {MOE3GemmInputIndex::WEIGHT_0, MOE3GemmInputIndex::WEIGHT_1, MOE3GemmInputIndex::WEIGHT_2};
        static constexpr std::array zps = {MOE3GemmInputIndex::ZP_0, MOE3GemmInputIndex::ZP_1, MOE3GemmInputIndex::ZP_2};
        for (size_t i = 0; i < weights.size(); ++i) {
            const auto weight_dt = params.get_input_layout(static_cast<size_t>(weights[i])).data_type;
            const auto supported = gemm_has_zp(config.has_zp, params.get_input_layout(static_cast<size_t>(zps[i])))
                                       ? std::vector<data_types>{data_types::u4, data_types::i4}
                                       : std::vector<data_types>{data_types::u4, data_types::i4, data_types::u8, data_types::i8};
            if (!one_of(weight_dt, supported)) {
                return false;
            }
        }
        return true;
    }

    // u3 weights run on their own int8 GEMMs where dynamic quantization applies; the OneDNN grouped matmuls choose
    // their activation precision per call
    static MoeGemmImpl select_grouped_gemm_impl(const RuntimeParams& params) {
        return MoE3GemmInt3Gemm::is_supported(params) ? MoeGemmImpl::int3_grouped_gemm : MoeGemmImpl::grouped_gemm;
    }

    // Weights without a batched GEMV OCL kernel decode through the grouped GEMM path instead
    static MoeGemmImpl select_decode_impl(const RuntimeParams& params, data_types weight_dt) {
        if (MoE3GemmInt3Gemv::is_supported(params)) {
            return MoeGemmImpl::int3_batched_gemv;
        }
        return is_batched_gemv_supported(weight_dt) ? MoeGemmImpl::batched_gemv : select_grouped_gemm_impl(params);
    }

    static MoeGemmImpl select_prefill_impl(const RuntimeParams& params, data_types weight_dt) {
        const auto& config = params.get_program().get_config();
        // No GEMV-based prefill for this weight type (u3): prefill goes through the grouped GEMM path
        if (!is_batched_gemv_supported(weight_dt) || config.get_moe_use_grouped_gemm_prefill()) {
            return select_grouped_gemm_impl(params);
        }
        return MoeGemmImpl::per_expert_onednn;
    }

    moe_3gemm_swiglu_opt_impl() : PrimitiveImplOCL(moe_3gemm_swiglu_opt::get_type_info_static()) {}
    moe_3gemm_swiglu_opt_impl(const program_node& node, const RuntimeParams& params) : moe_3gemm_swiglu_opt_impl() {
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<MoE3GemmRuntimeParams>();
        }
        init(node.as<moe_3gemm_fused_compressed>().get_primitive());

        const auto& config = params.get_program().get_config();

        // gpu mask gen kernel performance is worse than cpu mask gen, default is off
        force_gpu_mask_gen_prefill = config.get_moe_use_gpu_mask_gen_prefill();

        const auto& weight_dt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0)).data_type;
        decode_impl = select_decode_impl(params, weight_dt);
        prefill_impl = select_prefill_impl(params, weight_dt);
        onednn_dyn_quan = (prefill_impl == MoeGemmImpl::grouped_gemm || decode_impl == MoeGemmImpl::grouped_gemm) && is_onednn_dyn_quan_supported(params);
        dyn_quan_threshold = config.get_moe_dynamic_quantization_threshold();
        if (dyn_quan_threshold == 0) {
            // The u3 int8 GEMMs beat OneDNN u3 on f16 activations at every token count
            dyn_quan_threshold = uses_int3_gemm() ? 0 : onednn_dyn_quan_default_threshold;
        }
        if (uses_dyn_quan()) {
            for (auto proj : {MoE3GemmDynQuan::Projection::GATE_UP, MoE3GemmDynQuan::Projection::DOWN}) {
                dyn_quan_group_sizes[static_cast<size_t>(proj)] = MoE3GemmDynQuan::get_activation_group_size(params, proj);
            }
        }

        GPU_DEBUG_TRACE_DETAIL << "[DEBUG] moe_3gemm_swiglu_opt_impl(): prefill_impl=" << static_cast<int>(prefill_impl)
                               << ", decode_impl=" << static_cast<int>(decode_impl) << std::endl;

        if (decode_impl == MoeGemmImpl::int3_batched_gemv) {
            for (auto proj : {MoE3GemmInt3Gemv::Projection::GATE_UP, MoE3GemmInt3Gemv::Projection::DOWN}) {
                int3_gemv_nbs[static_cast<size_t>(proj)] = MoE3GemmInt3Gemv::get_nb(params, proj);
            }
        }
        batched_gemv_threshold = config.get_moe_batched_gemv_threshold();
        if (batched_gemv_threshold == 0) {
            // The u3 GEMV loses to the grouped GEMM much earlier than the other GEMVs
            batched_gemv_threshold = decode_impl == MoeGemmImpl::int3_batched_gemv ? MoE3GemmInt3Gemv::get_default_threshold(params) : 32;
        }
        GPU_DEBUG_TRACE_DETAIL << "[DEBUG] moe_3gemm_swiglu_opt_impl(): batched_gemv_threshold=" << batched_gemv_threshold << std::endl;

        // Weight provider: select based on OTD configuration.
        auto cur_moe = node.as<moe_3gemm_fused_compressed>().get_primitive();
        if (cur_moe->_otd.lru_expert_num > 0) {
            _weight_provider = std::make_shared<OffloadExpertWeightProvider>(cur_moe->_otd.lru_expert_num,
                                                                             cur_moe->_config,
                                                                             cur_moe->_otd.weight_bin_offsets,
                                                                             cur_moe->_otd.weights_path);
        } else {
            _weight_provider = std::make_shared<ResidentExpertWeightProvider>();
        }
        // The slot buffers of a dynamic model are laid out at the first inference: check their layouts at compilation
        if (_weight_provider->is_offloaded()) {
            const auto num_expert = static_cast<size_t>(cur_moe->_config.num_expert);
            for (const auto input : {MOE3GemmInputIndex::SCALE_0,
                                     MOE3GemmInputIndex::ZP_0,
                                     MOE3GemmInputIndex::SCALE_1,
                                     MOE3GemmInputIndex::ZP_1,
                                     MOE3GemmInputIndex::SCALE_2,
                                     MOE3GemmInputIndex::ZP_2}) {
                const auto& layout = params.get_input_layout(static_cast<size_t>(input));
                OPENVINO_ASSERT(!is_per_expert(layout, num_expert) || has_contiguous_expert_slices(layout, num_expert),
                                "MoE offload of ",
                                node.id(),
                                ": the expert slices of input ",
                                static_cast<size_t>(input),
                                " (",
                                layout.to_short_string(),
                                ") are not contiguous");
            }
        }

        // Don't change the order of stages
        add_stage(gather, params);
        add_stage(scatter, params);
        // The batched GEMV kernels have no code path for this weight type, so they are not built
        if (decode_impl == MoeGemmImpl::batched_gemv) {
            // Checked here: add_stage() swallows exceptions from kernel generation and drops the stage.
            check_gemv_shape(params);
            add_stage(mlp_gate_up, params);
            add_stage(mlp_down, params);
            add_stage(mlp_reduce, params);
        }
        if (decode_impl == MoeGemmImpl::int3_batched_gemv) {
            add_stage(int3_gemv_gate_up, params);
            add_stage(int3_gemv_down, params);
            add_stage(mlp_reduce, params);
        }
        if (is_grouped_gemm(prefill_impl) || is_grouped_gemm(decode_impl)) {
            add_stage(grouped_gemm_prefill_gather, params);
            add_stage(grouped_gemm_prefill_gather_aligned, params);
            add_stage(grouped_gemm_prefill_swiglu, params);
            add_stage(prefill_scatter_reduce_row_lut, params);
            if (uses_dyn_quan()) {
                add_stage(dyn_quan_quantize_gate_up, params);
                add_stage(dyn_quan_quantize_down, params);
                add_stage(dyn_quan_gather_hidden_states, params);
                add_stage(dyn_quan_gather_hidden_states_scales, params);
            }
            if (uses_int3_gemm()) {
                add_stage(int3_up, params);
                add_stage(int3_gate, params);
                add_stage(int3_down, params);
            }
        }
        if (needs_grouped_gpu_mask_gen()) {
            add_stage(uses_int3_gemm() ? int3_grouped_gemm_mask_gen : grouped_gemm_mask_gen, params);
        }
        if (decode_impl == MoeGemmImpl::batched_gemv && cur_moe->_otd.lru_expert_num > 0) {
            add_stage(mlp_gate_up_masked, params);
            add_stage(mlp_down_masked, params);
            if (params.prog->get_config().get_moe_lookahead_prefetch()) {
                add_stage(mlp_reduce_expert_order, params);
            }
        }
    }

    void init(const std::shared_ptr<const moe_3gemm_fused_compressed>& cur_moe) {
        _hidden_size = static_cast<int>(cur_moe->_config.hidden_size);
        _intermediate_size = static_cast<int>(cur_moe->_config.inter_size);
        _gate_up_group_size = static_cast<int>(get_group_size(cur_moe->_config, cur_moe->_config.hidden_size));
        _down_group_size = static_cast<int>(get_group_size(cur_moe->_config, cur_moe->_config.inter_size));
        _activation_type = cur_moe->_config.activation_type;
        GPU_DEBUG_TRACE_DETAIL << "[DEBUG] moe_3gemm_swiglu_opt prefill: group_size=" << cur_moe->_config.group_size
                               << ", gate_up_group_size=" << _gate_up_group_size << ", down_group_size=" << _down_group_size << std::endl;
    }

    void init_dnnl_weights(const std::shared_ptr<const moe_3gemm_fused_compressed>& cur_moe,
                           cldnn::engine& engine,
                           const struct moe_fusion_weights_base_addr& moe_fusion_wei_addr) {
        if (_dnnl_weights.size() == cur_moe->_config.num_expert) {
            return;
        }
        init(cur_moe);

        _dnnl_weights.resize(cur_moe->_config.num_expert);
        // Per-GEMM ic_group_size from scale shape; config.group_size can't represent gate/up vs down differing.
        const auto ic_group_size_from_scale = [](size_t ic, const cldnn::memory::ptr& scale_mem) {
            const auto& scale_shape = scale_mem->get_layout().get_shape();
            const size_t num_groups = (scale_shape.size() >= 3) ? scale_shape[2] : 1;
            return (num_groups <= 1) ? static_cast<int>(ic) : static_cast<int>(ic / num_groups);
        };
        for (size_t j = 0; j < cur_moe->_config.num_expert; j++) {
            auto& dnnl_weights = _dnnl_weights[j];
            dnnl_weights.resize(3);
            dnnl_weights[0].ic = _hidden_size;
            dnnl_weights[0].ic_group_size =
                moe_fusion_wei_addr.scale[0] ? ic_group_size_from_scale(_hidden_size, moe_fusion_wei_addr.scale[0]) : _gate_up_group_size;
            dnnl_weights[0].oc = _intermediate_size;
            dnnl_weights[1].ic = _hidden_size;
            dnnl_weights[1].ic_group_size =
                moe_fusion_wei_addr.scale[1] ? ic_group_size_from_scale(_hidden_size, moe_fusion_wei_addr.scale[1]) : _gate_up_group_size;
            dnnl_weights[1].oc = _intermediate_size;
            dnnl_weights[2].ic = _intermediate_size;
            dnnl_weights[2].ic_group_size =
                moe_fusion_wei_addr.scale[2] ? ic_group_size_from_scale(_intermediate_size, moe_fusion_wei_addr.scale[2]) : _down_group_size;
            dnnl_weights[2].oc = _hidden_size;
            if (should_validate_dnnl_weights()) {
                for (int i = 0; i < 3; i++) {
                    // Cross-check ic/ic_group_size against scale shape (drift caused u8 inf bug).
                    {
                        const auto& sshape = moe_fusion_wei_addr.scale[i]->get_layout().get_shape();
                        const size_t scale_num_groups = (sshape.size() >= 3) ? sshape[2] : 1;
                        OPENVINO_ASSERT(dnnl_weights[i].ic_group_size > 0, "moe_3gemm GEMM ", i, " ic_group_size must be > 0");
                        OPENVINO_ASSERT(dnnl_weights[i].ic % dnnl_weights[i].ic_group_size == 0,
                                        "moe_3gemm GEMM ",
                                        i,
                                        " ic=",
                                        dnnl_weights[i].ic,
                                        " not divisible by ic_group_size=",
                                        dnnl_weights[i].ic_group_size);
                        const auto expected_groups = dnnl_weights[i].ic / dnnl_weights[i].ic_group_size;
                        OPENVINO_ASSERT(static_cast<size_t>(expected_groups) == scale_num_groups,
                                        "moe_3gemm GEMM ",
                                        i,
                                        " ic_group_size=",
                                        dnnl_weights[i].ic_group_size,
                                        " (=> ",
                                        expected_groups,
                                        " groups) disagrees with scale num_groups=",
                                        scale_num_groups,
                                        " (scale shape=",
                                        sshape,
                                        ")");
                        if (moe_fusion_wei_addr.zp[i] && gemm_has_zp(cur_moe->_config.has_zp, moe_fusion_wei_addr.zp[i]->get_layout())) {
                            const auto& zshape = moe_fusion_wei_addr.zp[i]->get_layout().get_shape();
                            OPENVINO_ASSERT(zshape == sshape, "moe_3gemm GEMM ", i, " scale shape ", sshape, " does not match zp shape ", zshape);
                        }
                    }
                    // weight shape: [ic, oc], type: u4/i8
                    int64_t wei_offset =
                        j * get_bytes_count(static_cast<int64_t>(dnnl_weights[i].ic) * dnnl_weights[i].oc, moe_fusion_wei_addr.weight[i]->get_layout());
                    dnnl_weights[i].weight =
                        convert2dnnl(moe_fusion_wei_addr.weight[i], {dnnl_weights[i].ic, dnnl_weights[i].oc}, dnnl::memory::format_tag::ba, wei_offset);

                    // scale shape: [ic / ic_group_size, oc], type: f16
                    int64_t scale_offset = j * get_bytes_count(static_cast<int64_t>(dnnl_weights[i].ic) * dnnl_weights[i].oc / dnnl_weights[i].ic_group_size,
                                                               moe_fusion_wei_addr.scale[i]->get_layout());
                    dnnl_weights[i].scale = convert2dnnl(moe_fusion_wei_addr.scale[i],
                                                         {dnnl_weights[i].ic / dnnl_weights[i].ic_group_size, dnnl_weights[i].oc},
                                                         dnnl::memory::format_tag::ab,
                                                         scale_offset);

                    // zp shape: [ic / ic_group_size, oc], type: u4/i8
                    // Skip ZP memory allocation for symmetric quantization (has_zp=false) to save memory
                    if (gemm_has_zp(cur_moe->_config.has_zp, moe_fusion_wei_addr.zp[i]->get_layout())) {
                        OPENVINO_ASSERT(moe_fusion_wei_addr.zp[i]->get_layout().count() != 1,
                                        "moe_3gemm GEMM ",
                                        i,
                                        ": a zero point shared by all the experts is supported by the grouped GEMM only");
                        int64_t zp_offset = j * get_bytes_count(static_cast<int64_t>(dnnl_weights[i].ic) * dnnl_weights[i].oc / dnnl_weights[i].ic_group_size,
                                                                moe_fusion_wei_addr.zp[i]->get_layout());
                        dnnl_weights[i].zp = convert2dnnl(moe_fusion_wei_addr.zp[i],
                                                          {dnnl_weights[i].ic / dnnl_weights[i].ic_group_size, dnnl_weights[i].oc},
                                                          dnnl::memory::format_tag::ab,
                                                          zp_offset);
                    }
                }
            }
        }
    }

    void init_shared_primitives(cldnn::engine& engine, const struct moe_fusion_weights_base_addr& addr, int batch) {
        if (_shared_gate_proj && _shared_gate_proj->m_batch == batch) {
            return;
        }

        OPENVINO_ASSERT(addr.shared_weight[0], "MoE shared expert enabled (num_shared_expert > 0) but shared weight buffers are not bound");

        _shared_intermediate_size = static_cast<int>(addr.shared_weight[0]->get_layout().count() / _hidden_size);
        auto eng = engine.get_onednn_engine();
        using t = onednn_matmul::type;

        // Helper: returns true if the memory is a real ZP buffer (not a dynamic placeholder used for symmetric quantization).
        auto is_valid_zp = [](const memory::ptr& m) {
            return m && m->get_layout().data_type != data_types::dynamic;
        };

        // 1. Up (Standard Linear)
        auto up_w_dt = convert_data_type(addr.shared_weight[1]->get_layout().data_type);
        auto up_w = convert2dnnl(addr.shared_weight[1], {_hidden_size, _shared_intermediate_size}, dnnl::memory::format_tag::ba);
        auto up_s = addr.shared_scale[1]
                        ? convert2dnnl(addr.shared_scale[1], {_hidden_size / _gate_up_group_size, _shared_intermediate_size}, dnnl::memory::format_tag::ab)
                        : dnnl::memory();
        auto up_z = is_valid_zp(addr.shared_zp[1])
                        ? convert2dnnl(addr.shared_zp[1], {_hidden_size / _gate_up_group_size, _shared_intermediate_size}, dnnl::memory::format_tag::ab)
                        : dnnl::memory();
        _shared_up_proj = std::make_shared<onednn_linear>(onednn_linear::create(eng,
                                                                                dnnl::memory::data_type::f16,
                                                                                up_w_dt,
                                                                                batch,
                                                                                _hidden_size,
                                                                                _shared_intermediate_size,
                                                                                _gate_up_group_size,
                                                                                t::none,
                                                                                up_w,
                                                                                up_s,
                                                                                up_z));

        // 2. Gate (SiLU + BinMul)
        auto gate_w_dt = convert_data_type(addr.shared_weight[0]->get_layout().data_type);
        auto gate_w = convert2dnnl(addr.shared_weight[0], {_hidden_size, _shared_intermediate_size}, dnnl::memory::format_tag::ba);
        auto gate_s = addr.shared_scale[0]
                          ? convert2dnnl(addr.shared_scale[0], {_hidden_size / _gate_up_group_size, _shared_intermediate_size}, dnnl::memory::format_tag::ab)
                          : dnnl::memory();
        auto gate_z = is_valid_zp(addr.shared_zp[0])
                          ? convert2dnnl(addr.shared_zp[0], {_hidden_size / _gate_up_group_size, _shared_intermediate_size}, dnnl::memory::format_tag::ab)
                          : dnnl::memory();
        _shared_gate_proj = std::make_shared<onednn_linear>(onednn_linear::create(eng,
                                                                                  dnnl::memory::data_type::f16,
                                                                                  gate_w_dt,
                                                                                  batch,
                                                                                  _hidden_size,
                                                                                  _shared_intermediate_size,
                                                                                  _gate_up_group_size,
                                                                                  t::with_gate_act_bin_mul,
                                                                                  gate_w,
                                                                                  gate_s,
                                                                                  gate_z,
                                                                                  moe_activation_to_dnnl_algo(_activation_type)));

        // 3. Scalar Gate (Sigmoid)
        // It is very small weight with shape of [Hidden, 1], and not need to keep compressed, so KeepMOE3GemmConstPrecision will not keep its precision and
        // ConvertPrecision will convert to f16. So Scalar gate is [Hidden, 1], f16 weights, no scale/zp for now
        dnnl::memory sg_w;
        dnnl::memory::data_type sg_w_dt = dnnl::memory::data_type::f16;
        if (addr.shared_weight[3]) {
            sg_w_dt = convert_data_type(addr.shared_weight[3]->get_layout().data_type);
            sg_w = convert2dnnl(addr.shared_weight[3], {_hidden_size, 1}, dnnl::memory::format_tag::ba);
        }

        if (sg_w) {
            _shared_gate_gate_proj = std::make_shared<onednn_linear>(
                onednn_linear::
                    create(eng, dnnl::memory::data_type::f16, sg_w_dt, batch, _hidden_size, 1, -1, t::with_sigmoid, sg_w, dnnl::memory(), dnnl::memory()));
        }

        // 4. Down (BinMul + Sum)
        auto down_w_dt = convert_data_type(addr.shared_weight[2]->get_layout().data_type);
        auto down_w = convert2dnnl(addr.shared_weight[2], {_shared_intermediate_size, _hidden_size}, dnnl::memory::format_tag::ba);
        auto down_s = addr.shared_scale[2]
                          ? convert2dnnl(addr.shared_scale[2], {_shared_intermediate_size / _down_group_size, _hidden_size}, dnnl::memory::format_tag::ab)
                          : dnnl::memory();
        auto down_z = is_valid_zp(addr.shared_zp[2])
                          ? convert2dnnl(addr.shared_zp[2], {_shared_intermediate_size / _down_group_size, _hidden_size}, dnnl::memory::format_tag::ab)
                          : dnnl::memory();
        _shared_down_proj = std::make_shared<onednn_linear>(onednn_linear::create(eng,
                                                                                  dnnl::memory::data_type::f16,
                                                                                  down_w_dt,
                                                                                  batch,
                                                                                  _shared_intermediate_size,
                                                                                  _hidden_size,
                                                                                  _down_group_size,
                                                                                  t::with_bin_mul_sum,
                                                                                  down_w,
                                                                                  down_s,
                                                                                  down_z));
    }

    void execute_shared_expert(dnnl::stream& stream, int batch, memory::ptr input_mem, memory::ptr output_mem, scratch_buffers& scratch) {
        if (!_shared_gate_proj || !_shared_up_proj || !_shared_down_proj || !_shared_gate_gate_proj) {
            return;
        }

        auto input_dnnl = convert2dnnl(input_mem, {batch, _hidden_size}, dnnl::memory::format_tag::ab);
        auto output_dnnl = convert2dnnl(output_mem, {batch, _hidden_size}, dnnl::memory::format_tag::ab);

        auto up_mem_dnnl = convert2dnnl(scratch.up, {batch, _shared_intermediate_size}, dnnl::memory::format_tag::ab);
        auto gate_mem_dnnl = convert2dnnl(scratch.gate, {batch, _shared_intermediate_size}, dnnl::memory::format_tag::ab);
        // Routed computation is complete; reuse its scratch without modifying the routing input.
        auto scalar_gate_mem = scratch.routing_weights;
        auto scalar_gate_dnnl = convert2dnnl(scalar_gate_mem, {batch, 1}, dnnl::memory::format_tag::ab);

        // 1. Up Proj
        _shared_up_proj->forward(stream, batch, input_dnnl, up_mem_dnnl, dnnl::memory());

        // 2. Gate Proj (Fused with SiLU and BinMul(up))
        _shared_gate_proj->forward(stream, batch, input_dnnl, gate_mem_dnnl, up_mem_dnnl);

        // 3. Scalar Gate Proj (Fused with Sigmoid)
        _shared_gate_gate_proj->forward(stream, batch, input_dnnl, scalar_gate_dnnl, dnnl::memory());

        // 4. Down Proj (Fused with BinMul(Scalar) and Sum)
        _shared_down_proj->forward(stream, batch, gate_mem_dnnl, output_dnnl, scalar_gate_dnnl);
    }

    void save(BinaryOutputBuffer& ob) const override {
        PrimitiveImplOCL::save(ob);
        ob << force_gpu_mask_gen_prefill;
        ob << make_data(&prefill_impl, sizeof(prefill_impl));
        ob << make_data(&decode_impl, sizeof(decode_impl));
        for (size_t nb : int3_gemv_nbs) {
            ob << nb;
        }
        ob << batched_gemv_threshold;
        ob << onednn_dyn_quan << dyn_quan_threshold;
        for (size_t group_size : dyn_quan_group_sizes) {
            ob << group_size;
        }
    }

    void load(BinaryInputBuffer& ib) override {
        PrimitiveImplOCL::load(ib);
        // Read execution-path flags before init() so any future init() logic
        // that depends on them sees the deserialized (not default) values.
        ib >> force_gpu_mask_gen_prefill;
        ib >> make_data(&prefill_impl, sizeof(prefill_impl));
        ib >> make_data(&decode_impl, sizeof(decode_impl));
        for (size_t& nb : int3_gemv_nbs) {
            ib >> nb;
        }
        ib >> batched_gemv_threshold;
        ib >> onednn_dyn_quan >> dyn_quan_threshold;
        for (size_t& group_size : dyn_quan_group_sizes) {
            ib >> group_size;
        }
        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());
        auto cur_moe = impl_params->typed_desc<moe_3gemm_fused_compressed>();
        init(cur_moe);
        if (cur_moe->_otd.lru_expert_num > 0) {
            _weight_provider = std::make_shared<OffloadExpertWeightProvider>(cur_moe->_otd.lru_expert_num,
                                                                             cur_moe->_config,
                                                                             cur_moe->_otd.weight_bin_offsets,
                                                                             cur_moe->_otd.weights_path);
        } else {
            _weight_provider = std::make_shared<ResidentExpertWeightProvider>();
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        auto cur_moe = make_deep_copy<moe_3gemm_swiglu_opt_impl>(this);
        cur_moe->_dnnl_weights = _dnnl_weights;
        cur_moe->_hidden_size = _hidden_size;
        cur_moe->_intermediate_size = _intermediate_size;
        cur_moe->_gate_up_group_size = _gate_up_group_size;
        cur_moe->_down_group_size = _down_group_size;
        cur_moe->_weight_provider = _weight_provider;  // shared across clones within the same network
#    ifdef OV_GPU_WITH_OCL_RT
        cur_moe->_les_owner = nullptr;
        cur_moe->_lookahead.reset();
        cur_moe->_les_decode_metadata = {};
        cur_moe->_next_les_decode_metadata = 0;
#    endif
        cur_moe->force_gpu_mask_gen_prefill = force_gpu_mask_gen_prefill;
        cur_moe->prefill_impl = prefill_impl;
        cur_moe->decode_impl = decode_impl;
        cur_moe->int3_gemv_nbs = int3_gemv_nbs;
        cur_moe->batched_gemv_threshold = batched_gemv_threshold;
        cur_moe->onednn_dyn_quan = onednn_dyn_quan;
        cur_moe->dyn_quan_threshold = dyn_quan_threshold;
        cur_moe->dyn_quan_group_sizes = dyn_quan_group_sizes;
        cur_moe->_activation_type = _activation_type;
        return cur_moe;
    }

    // Notice: don't change the order of internal buffers, it is defined in MOE3GemmInternalBufferIdx
    std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        auto cur_moe = params.typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = cur_moe->_config;
        size_t max_topk = static_cast<size_t>(config.top_k);
        size_t expert_num = static_cast<size_t>(config.num_expert);
        auto hidden_states_layout = params.input_layouts[0];
        auto token_num = get_seq_len(hidden_states_layout);
        auto data_type = hidden_states_layout.data_type;
        bool has_shared_expert = params.input_layouts.size() > static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT);

        std::vector<BufferDescriptor> internal_buffers;
        // Prefill allocates max_topk * token_num rows for the gathered input and the GEMM outputs
        auto max_batch = has_shared_expert ? (max_topk + 1) * token_num : max_topk * token_num;
        layout layout_gateup_out(ov::Shape{max_batch, static_cast<size_t>(config.inter_size)}, data_type, cldnn::format::bfyx);
        layout layout_down_out(ov::Shape{max_batch, static_cast<size_t>(config.hidden_size)}, data_type, cldnn::format::bfyx);
        internal_buffers.emplace_back(layout_gateup_out, false);  // 0: up output (GPU-only)
        internal_buffers.emplace_back(layout_down_out, false);    // 1: down output (GPU-only)
        // onednn: scratch.x, scratch.routing_weights = gather(x, ...)
        //         scratch.up = up(scratch.x)
        //         scratch.gate = gate(scratch.x) * scratch.up
        //         scratch.y = down(scratch.gate) * routing_weights
        // 2: up/gate input, scratch.x has same layout with down output (GPU-only). With dynamic quantization it holds the
        // int8 gathered rows instead, the gate/up input and then the down input.
        const bool dyn_quan = uses_dyn_quan(select_impl(token_num), token_num);
        size_t gate_up_input_size = static_cast<size_t>(config.hidden_size);
        if (dyn_quan) {
            const size_t max_k = std::max(config.hidden_size, config.inter_size);
            gate_up_input_size = std::max(gate_up_input_size, ceil_div(max_k, ov::element::Type(data_type).size()));
        }
        internal_buffers.emplace_back(layout(ov::Shape{max_batch, gate_up_input_size}, data_type, cldnn::format::bfyx), false);
        layout routing_layout(ov::Shape{max_batch}, data_type, cldnn::format::bfyx);
        internal_buffers.emplace_back(routing_layout, false);     // 3: routing_weights
        internal_buffers.emplace_back(layout_gateup_out, false);  // 4: gate output, scratch.gate has same layout with up (GPU-only)

        // expert masks for gpu
        layout index_layout(ov::Shape{expert_num, token_num}, ov::element::i32, cldnn::format::bfyx);
        internal_buffers.emplace_back(index_layout, false);  // 5: expert_mask_batch
        internal_buffers.emplace_back(index_layout, false);  // 6: expert_mask_topk

        GPU_DEBUG_TRACE_DETAIL << "[DEBUG] get_internal_buffer_descs(): prefill_impl=" << static_cast<int>(prefill_impl)
                               << ", decode_impl=" << static_cast<int>(decode_impl) << std::endl;
        // for grouped_gemm: scatter_reduce via moe_scatter_reduction_row_lut; gather uses the token idx buffer, OneDNN desc uses the grouped offsets
        if ((is_grouped_gemm(prefill_impl) || is_grouped_gemm(decode_impl)) && needs_gather_scratch(token_num)) {
            // Only the grouped GPU mask gen writes the per-expert buffers (one entry per activated expert).
            layout layout_unused(ov::Shape{1}, ov::element::i32, cldnn::format::bfyx);
            layout layout_per_expert(ov::Shape{expert_num}, ov::element::i32, cldnn::format::bfyx);
            const bool grouped_decode = needs_grouped_gpu_mask_gen();
            internal_buffers.emplace_back(grouped_decode ? layout_per_expert : layout_unused, false);  // 7: activated expert ids
            internal_buffers.emplace_back(grouped_decode ? layout_per_expert : layout_unused, false);  // 8: token len per activated expert
            layout layout_token_idx(ov::Shape{token_num * max_topk}, ov::element::i32, cldnn::format::bfyx);
            internal_buffers.emplace_back(layout_token_idx, false);  // 9: flat token idx per expert (for gather)
            internal_buffers.emplace_back(layout_unused, false);     // 10: actual_used_expert_num (written by the mask gen, not read back)
            // int32_t end-offsets per expert for OneDNN grouped memory descriptor
            // offsets[e] = sum(n_0..n_e), the exclusive end index of expert e in the flat buffer
            layout layout_grouped_offsets(ov::Shape{expert_num}, ov::element::i32, cldnn::format::bfyx);
            internal_buffers.emplace_back(layout_grouped_offsets, false);  // 11: grouped end-offsets
            internal_buffers.emplace_back(layout_token_idx, false);        // 12: row_lut
            if (dyn_quan) {
                // Shared by the gate/up input and the down input, which is quantized after gate and up are done
                const size_t gate_up_groups = dyn_quan_groups(MoE3GemmDynQuan::Projection::GATE_UP);
                const size_t rows = token_num * max_topk;
                const size_t row_groups = std::max(gate_up_groups, dyn_quan_groups(MoE3GemmDynQuan::Projection::DOWN));
                internal_buffers.emplace_back(layout(ov::Shape{rows, row_groups}, ov::element::f16, cldnn::format::bfyx), false);  // 13
                // The scales of the hidden states quantized once per token, gathered into 13
                internal_buffers.emplace_back(layout(ov::Shape{token_num, gate_up_groups}, ov::element::f16, cldnn::format::bfyx), false);  // 14
            } else {
                internal_buffers.emplace_back(layout_unused, false);  // 13: no quantized GEMM input in this call
                internal_buffers.emplace_back(layout_unused, false);  // 14: no quantized hidden states in this call
            }
            if (uses_int3_gemm()) {
                const size_t rows = token_num * max_topk;
                const size_t max_tiles = MoE3GemmInt3Gemm::get_max_tiles(expert_num, rows);
                internal_buffers.emplace_back(layout(ov::Shape{max_tiles * 2}, ov::element::i32, cldnn::format::bfyx), false);  // 15
            }
        }

        if (_weight_provider->is_offloaded()) {
            // The slots keep the loaded experts between the executions, so they have fixed indices whatever the other buffers are
            const layout layout_unused(ov::Shape{1}, ov::element::i32, cldnn::format::bfyx);
            OPENVINO_ASSERT(internal_buffers.size() <= MOE_INTERNAL_BUFFER_OTD_SCALE_SLOTS, "MoE buffers overflow into the reserved OTD slot indices");
            while (internal_buffers.size() < MOE_INTERNAL_BUFFER_OTD_SCALE_SLOTS) {
#    ifdef OV_GPU_WITH_OCL_RT
                if (internal_buffers.size() == MOE_INTERNAL_BUFFER_ROW_LUT && token_num > 1 && select_impl(token_num) == MoeGemmImpl::batched_gemv &&
                    params.prog->get_config().get_moe_lookahead_prefetch()) {
                    internal_buffers.emplace_back(layout(ov::Shape{token_num * max_topk}, ov::element::i32, cldnn::format::bfyx), false);
                    continue;
                }
#    endif
                internal_buffers.emplace_back(layout_unused, false);
            }
            // Not shareable: the engine must neither pool the slots with other buffers nor free them between the executions
            const auto slots = [&](size_t input) {
                const auto& input_layout = params.input_layouts[input];
                if (!is_per_expert(input_layout, expert_num)) {
                    return BufferDescriptor(layout_unused, false, false);
                }
                return BufferDescriptor(get_slot_layout(input_layout, _weight_provider->resident_capacity(), expert_num), false, false);
            };
            for (size_t i = 0; i < 3; i++) {
                internal_buffers.push_back(slots(static_cast<size_t>(MOE3GemmInputIndex::SCALE_0) + 3 * i));  // 16-18: scales
            }
            for (size_t i = 0; i < 3; i++) {
                internal_buffers.push_back(slots(static_cast<size_t>(MOE3GemmInputIndex::ZP_0) + 3 * i));  // 19-21: zero points
            }
        }
        return internal_buffers;
    }

    void prepare_internal_buffers(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, scratch_buffers& scratch, size_t token_num) {
        const auto& intermediates_memories = instance.get_intermediates_memories();

        // topk_id / topk_weights are read from inputs (computed by MoERouterFused).
        scratch.topk_weights = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::TOPK_WEIGHTS));
        scratch.topk_id = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::TOPK_INDICES));
        scratch.up = intermediates_memories[MOE_INTERNAL_BUFFER_UP_OUTPUT];
        scratch.y = intermediates_memories[MOE_INTERNAL_BUFFER_DOWN_OUTPUT];
        // Routing weights scratch buffer (used in prefill paths and reused as shared_gate_vals in batched GEMV)
        scratch.routing_weights = intermediates_memories[MOE_INTERNAL_BUFFER_ROUTING_WEIGHTS];
        if (needs_gather_scratch(token_num)) {
            scratch.x = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
            scratch.gate = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_OUTPUT];
        }
        // Per-expert masks feed only the per-expert onednn loop, which the other paths fall back to only with offloaded
        // experts. Creating them costs two sub-buffers per expert in every layer (~0.4 ms per layer for 256 experts), so a
        // single-token step creates them only when it falls back (exec_per_expert_onednn_linear).
        const bool needs_expert_masks = select_impl(token_num) == MoeGemmImpl::per_expert_onednn || _weight_provider->is_offloaded();
        if (token_num > 1 && needs_expert_masks) {
            prepare_expert_masks(instance, scratch, token_num);
        }

        prepare_weight_pointers(instance, scratch);
    }

    static void prepare_expert_masks(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, scratch_buffers& scratch, size_t token_num) {
        const auto& intermediates_memories = instance.get_intermediates_memories();
        auto& engine = instance.get_network().get_engine();
        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;
        int expert_num = static_cast<int>(config.num_expert);
        scratch.expert_masks.resize(expert_num);
        for (int i = 0; i < expert_num; i++) {
            auto mask_layout = cldnn::layout({static_cast<int>(token_num)}, cldnn::data_types::i32, cldnn::format::get_default_format(1));
            scratch.expert_masks[i].batch =
                engine.create_subbuffer(*intermediates_memories[MOE_INTERNAL_BUFFER_EXPERT_MASK_BATCH], mask_layout, i * token_num * sizeof(int32_t));
            scratch.expert_masks[i].topk =
                engine.create_subbuffer(*intermediates_memories[MOE_INTERNAL_BUFFER_EXPERT_MASK_TOPK], mask_layout, i * token_num * sizeof(int32_t));
        }
    }

    static void get_expert_mask_from_gpu(const MOECompressed::Config& config,
                                         memory::ptr mem,
                                         stream& stream,
                                         expert_mask_cpu& expert_mask,
                                         size_t actual_token_num) {
        // shape: [token_num, topk]
        auto layout = mem->get_layout();

        int max_expert_num = static_cast<int>(config.num_expert);
        int max_topk = static_cast<int>(config.top_k);
        int max_tokens = static_cast<int>(actual_token_num);

        expert_mask.pred_flag.resize(max_expert_num, 0);
        expert_mask.batch.resize(max_expert_num, {});
        expert_mask.topk.resize(max_expert_num, {});

        GPU_DEBUG_TRACE_DETAIL << "[DEBUG] get_expert_mask_from_gpu: max_expert_num=" << max_expert_num << ", max_topk=" << max_topk
                               << ", max_tokens=" << max_tokens << std::endl;
        std::vector<int32_t> buf(max_topk * max_tokens);
        mem->copy_to(stream, buf.data(), 0, 0, buf.size() * sizeof(int32_t), true);

        for (int b = 0; b < max_tokens; b++) {
            auto* tok_p = &buf[b * max_topk];
            for (int t = 0; t < max_topk; t++) {
                auto expert_no = tok_p[t];
                if (expert_no >= max_expert_num) {
                    OPENVINO_THROW("expert_no ", expert_no, " exceed max_expert_num ", max_expert_num);
                }

                expert_mask.batch[expert_no].push_back(b);
                expert_mask.topk[expert_no].push_back(t + b * max_topk);
                expert_mask.pred_flag[expert_no] = 1;
            }
        }
        {
            // check if the result is ok
            int count = 0;
            for (int no = 0; no < max_expert_num; no++) {
                count += static_cast<int>(expert_mask.batch[no].size());
            }
            OPENVINO_ASSERT(count == max_topk * max_tokens,
                            "With max_expert_num=",
                            max_expert_num,
                            ",max_topk=",
                            max_topk,
                            ",max_tokens=",
                            max_tokens,
                            " should have ",
                            max_topk * max_tokens,
                            " tokens, but current is ",
                            count);
        }
    }

    static void copy_expert_mask_to_gpu(stream& stream, const expert_mask_cpu& expert_mask, size_t expert_no, expert_mask_gpu& expert_mask_mem) {
        auto size = expert_mask.batch[expert_no].size() * sizeof(int);
        expert_mask_mem.batch->copy_from(stream, expert_mask.batch[expert_no].data(), 0, 0, size, true);
        expert_mask_mem.topk->copy_from(stream, expert_mask.topk[expert_no].data(), 0, 0, size, true);
    }

    cldnn::event::ptr execute_stage(const std::vector<cldnn::event::ptr>& events,
                                    cldnn::primitive_inst& instance,
                                    Stage& stage,
                                    std::vector<memory::ptr> inputs,
                                    std::vector<memory::ptr> outputs,
                                    const std::vector<size_t>& global,
                                    const std::vector<size_t>& local,
                                    bool needs_completion_event = false,
                                    std::vector<int> scalar_inputs = {}) const {
        OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("moe_3gemm_swiglu_opt_impl::execute_stage"));
        cldnn::stream& stream = instance.get_network().get_stream();
        cldnn::kernel_arguments_data args;
        cldnn::kernel_arguments_desc desc;

        GPU_DEBUG_TRACE_DETAIL << "moe::execute_stage: " << stage.kernel->get_id() << std::endl;
        for (uint32_t i = 0; i < inputs.size(); i++) {
            desc.arguments.push_back({ArgumentDescriptor::Types::INPUT, i});
            args.inputs.push_back(inputs[i]);
            GPU_DEBUG_TRACE_DETAIL << "\tinput[" << i << "]: " << inputs[i]->get_layout().to_short_string() << std::endl;
        }

        for (uint32_t i = 0; i < outputs.size(); i++) {
            desc.arguments.push_back({ArgumentDescriptor::Types::OUTPUT, i});
            args.outputs.push_back(outputs[i]);
            GPU_DEBUG_TRACE_DETAIL << "\toutput[" << i << "]: " << outputs[i]->get_layout().to_short_string() << std::endl;
        }

        cldnn::scalars_desc scalar_desc;
        if (!scalar_inputs.empty()) {
            scalar_desc.resize(scalar_inputs.size());
            for (uint32_t i = 0; i < scalar_inputs.size(); i++) {
                desc.arguments.push_back({ArgumentDescriptor::Types::SCALAR, i});
                scalar_desc[i].t = ScalarDescriptor::Types::INT32;
                scalar_desc[i].v.s32 = scalar_inputs[i];
            }
            args.scalars = &scalar_desc;
            GPU_DEBUG_TRACE_DETAIL << "\tscalar_inputs: ";
            for (const auto& scalar : scalar_inputs) {
                GPU_DEBUG_TRACE_DETAIL << scalar << " ";
            }
            GPU_DEBUG_TRACE_DETAIL << std::endl;
        }

        stream.set_arguments(*stage.kernel, desc, args);
        desc.workGroups.global = global;
        desc.workGroups.local = local;

        if (global.size() == 2) {
            GPU_DEBUG_TRACE_DETAIL << "\tgws = {" << global[0] << ", " << global[1] << "}" << std::endl;
            GPU_DEBUG_TRACE_DETAIL << "\tlws = {" << local[0] << ", " << local[1] << "}" << std::endl;
        } else if (global.size() == 3) {
            GPU_DEBUG_TRACE_DETAIL << "\tgws = {" << global[0] << ", " << global[1] << ", " << global[2] << "}" << std::endl;
            GPU_DEBUG_TRACE_DETAIL << "\tlws = {" << local[0] << ", " << local[1] << ", " << local[2] << "}" << std::endl;
        }

        kernel_dump_info.add_entry_point(stage.kernel->get_id());

        return stream.enqueue_kernel(*stage.kernel, desc, {}, events, needs_completion_event);
    }

    static auto get_input_info(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, int idx) {
        auto mem = instance.input_memory_ptr(idx);
        auto dep = instance.dependencies()[idx];
        auto layout = dep.first->get_impl_params()->get_output_layout(dep.second);
        return std::make_tuple(mem, layout);
    }

    // Batched GEMV path: handles token_num >= 1 with optimized GEMV kernels.
    // Each workgroup processes one (token, expert) pair. Avoids gather/scatter/CPU-sync overhead of prefill paths.
    // Supports shared expert: EXPERTS_PER_TOKEN = MAX_TOPK + 1 when shared expert is enabled.
    cldnn::event::ptr exec_batched_gemv(const std::vector<cldnn::event::ptr>& events,
                                        typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                        scratch_buffers& scratch,
                                        size_t token_num,
                                        bool predict) {
        auto& cur_net = instance.get_network();
        auto& stream = cur_net.get_stream();
        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        int max_topk = static_cast<int>(cur_moe->_config.top_k);

        auto hidden_states_mem_ptr = std::get<0>(get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)));
        auto routing_mem_ptr = scratch.topk_weights;
        _hidden_size = static_cast<int>(cur_moe->_config.hidden_size);
        _intermediate_size = static_cast<int>(cur_moe->_config.inter_size);

        const size_t subgroup_size = get_gemv_subgroup_size(*instance.get_impl_params());

        auto batch_mem_ptr = scratch.topk_id;
#    ifdef OV_GPU_WITH_OCL_RT
        const bool demand_les = _les_owner != nullptr && predict && _weight_provider->is_offloaded() && _weight_provider->resident_capacity() > 0;
        const auto* multi_token_waves_env = std::getenv("MOE_LES_MULTITOKEN_WAVES");
        const std::string_view multi_token_waves = multi_token_waves_env ? multi_token_waves_env : "1";
        const bool split_les = demand_les && (token_num == 1 || multi_token_waves == "1");
        if (split_les) {
            OPENVINO_ASSERT(mlp_gate_up_masked->kernel != nullptr,
                            "Split LES execution is missing the masked gate/up kernel. The cached model may have been compiled with ",
                            "GPU_MOE_LOOKAHEAD_PREFETCH=false.");
        }
        const bool compare = demand_les && moe_otd::les_prediction_compare_enabled() && !_lookahead->has_no_speculative_slots(instance.id());
        std::vector<uint32_t> experts;
        static const bool predict_before_readback = [] {
            const auto* value = std::getenv("OV_GPU_LES_PREDICT_BEFORE_READBACK");
            return value == nullptr || std::string_view(value) != "0";
        }();
        if (predict && predict_before_readback) {
            enqueue_lookahead_prediction(events, instance, token_num);
        }
        if (split_les || compare) {
            experts.resize(token_num * static_cast<size_t>(max_topk));
            if (stream.get_queue_type() == cldnn::QueueTypes::in_order) {
                stream.finish();
            } else {
                stream.wait_for_events(events);
            }
            scratch.topk_id->copy_to(stream, experts.data(), 0, 0, experts.size() * sizeof(uint32_t), true);
        }
        if (predict && !predict_before_readback) {
            enqueue_lookahead_prediction(events, instance, token_num);
        }
        if (split_les || compare) {
            if (compare) {
                _lookahead->record_recall(instance.id(), experts);
            }
            for (auto expert : experts) {
                OPENVINO_ASSERT(expert < static_cast<uint32_t>(cur_moe->_config.num_expert),
                                "Lookahead TopK readback outside expert range: layer=",
                                instance.id(),
                                ", expert=",
                                expert,
                                ", count=",
                                cur_moe->_config.num_expert,
                                ", layout=",
                                scratch.topk_id->get_layout().to_short_string());
            }
        }
        if (split_les && _has_shared_expert && token_num > 1 &&
            std::unordered_set<uint32_t>(experts.begin(), experts.end()).size() > _weight_provider->resident_capacity()) {
            return exec_split_onednn_waves(events, stream, instance, scratch, experts, token_num);
        }
        if (!split_les) {
            if (demand_les) {
                _lookahead->demand_partitioned(instance.id());
                static const bool time_drain = std::getenv("MOE_LES_TIME_VERIFIER_DRAIN") != nullptr;
                if (time_drain && token_num > 1) {
                    const auto start = std::chrono::steady_clock::now();
                    _lookahead->prefetcher().drain();
                    const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start);
                    std::ostringstream message;
                    message << "LES_VERIFIER_DRAIN layer=" << instance.id() << " rows=" << token_num << " ns=" << elapsed.count() << '\n';
                    std::cerr << message.str();
                } else {
                    _lookahead->prefetcher().drain();
                }
            }
#    else
        const bool split_les = false;
        {
#    endif
            batch_mem_ptr = get_batched_gemv_expert_ids(stream, instance, scratch, token_num);
#    ifdef OV_GPU_WITH_OCL_RT
            if (predict) {
                if (!demand_les) {
                    _lookahead->demand_partitioned(instance.id());
                }
                _lookahead->prefetch(&instance);
            }
#    endif
            if (!batch_mem_ptr &&
                (predict || token_num == 1 || _has_shared_expert || !mlp_gate_up_masked->kernel || _weight_provider->resident_capacity() == 0)) {
                return exec_batched_gemv_fallback(events, stream, instance, scratch, token_num);
            }
            if (!batch_mem_ptr) {
                set_otd_weight_pointers(instance, scratch);
            }
        }

        // gate
        const auto& mlp_gate_wei_mem = scratch.moe_fusion_wei_addr.weight[0];
        const auto& mlp_gate_scale_mem = scratch.moe_fusion_wei_addr.scale[0];
        const auto& mlp_gate_zp_mem = scratch.moe_fusion_wei_addr.zp[0];

        // up
        const auto& mlp_up_wei_mem = scratch.moe_fusion_wei_addr.weight[1];
        const auto& mlp_up_scale_mem = scratch.moe_fusion_wei_addr.scale[1];
        const auto& mlp_up_zp_mem = scratch.moe_fusion_wei_addr.zp[1];

        // down
        const auto& mlp_down_wei_mem = scratch.moe_fusion_wei_addr.weight[2];
        const auto& mlp_down_scale_mem = scratch.moe_fusion_wei_addr.scale[2];
        const auto& mlp_down_zp_mem = scratch.moe_fusion_wei_addr.zp[2];
        event::ptr ret;

        size_t compute_experts = static_cast<size_t>(max_topk);
        Stage* stage_gate_up = mlp_gate_up.get();
        Stage* stage_down = mlp_down.get();

        std::vector<memory::ptr> extra_args_gate_up;
        std::vector<memory::ptr> extra_args_down;

        if (_has_shared_expert) {
            compute_experts += 1;

            extra_args_gate_up = {scratch.moe_fusion_wei_addr.shared_weight[0],
                                  scratch.moe_fusion_wei_addr.shared_scale[0],
                                  scratch.moe_fusion_wei_addr.shared_zp[0],
                                  scratch.moe_fusion_wei_addr.shared_weight[1],
                                  scratch.moe_fusion_wei_addr.shared_scale[1],
                                  scratch.moe_fusion_wei_addr.shared_zp[1],
                                  scratch.moe_fusion_wei_addr.shared_weight[3],
                                  scratch.routing_weights};  // reused as shared_gate_out [token_num]

            extra_args_down = {scratch.moe_fusion_wei_addr.shared_weight[2],
                               scratch.moe_fusion_wei_addr.shared_scale[2],
                               scratch.moe_fusion_wei_addr.shared_zp[2]};
        }

        GPU_DEBUG_TRACE_DETAIL << "\nexec_batched_gemv(): token_num=" << token_num << ", max_topk=" << max_topk << ", has_shared=" << _has_shared_expert
                               << std::endl;

        {
            std::vector<std::pair<const char*, event::ptr>> trace_events;
            bool pass_a = false;
            auto enqueue_pairs = [&](const std::vector<event::ptr>& dependencies, const memory::ptr& indices, const memory::ptr& mask) {
                std::vector<memory::ptr> args_gate_up =
                    {indices, mlp_gate_wei_mem, mlp_gate_scale_mem, mlp_gate_zp_mem, mlp_up_wei_mem, mlp_up_scale_mem, mlp_up_zp_mem};
                if (mask) {
                    args_gate_up.insert(args_gate_up.begin() + 1, mask);
                }
                if (_has_shared_expert) {
                    args_gate_up.insert(args_gate_up.end(), extra_args_gate_up.begin(), extra_args_gate_up.end());
                }
                args_gate_up.push_back(hidden_states_mem_ptr);

                auto ret_event = execute_stage(dependencies,
                                               instance,
                                               mask ? *mlp_gate_up_masked : *stage_gate_up,
                                               args_gate_up,
                                               {scratch.up},
                                               {token_num * compute_experts, subgroup_size, static_cast<size_t>(_intermediate_size / N_BLOCK)},
                                               {1, subgroup_size, SUBGROUP_NUM},
                                               split_les);
                if (split_les && moe_otd::les_trace_enabled()) {
                    trace_events.emplace_back(pass_a ? "pass_a_gate" : "pass_b_gate", ret_event);
                }

                std::vector<memory::ptr> args_down = {indices, mlp_down_wei_mem, mlp_down_scale_mem, mlp_down_zp_mem};
                if (mask) {
                    args_down.insert(args_down.begin() + 1, mask);
                }
                if (_has_shared_expert) {
                    args_down.insert(args_down.end(), extra_args_down.begin(), extra_args_down.end());
                }
                args_down.push_back(scratch.up);
                args_down.push_back(routing_mem_ptr);
                if (_has_shared_expert) {
                    args_down.push_back(scratch.routing_weights);
                }
                ret_event = execute_stage({ret_event},
                                          instance,
                                          mask ? *mlp_down_masked : *stage_down,
                                          args_down,
                                          {scratch.y},
                                          {token_num * compute_experts, subgroup_size, static_cast<size_t>(_hidden_size / N_BLOCK)},
                                          {1, subgroup_size, SUBGROUP_NUM},
                                          split_les);
                if (split_les && moe_otd::les_trace_enabled()) {
                    trace_events.emplace_back(pass_a ? "pass_a_down" : "pass_b_down", ret_event);
                }
                return ret_event;
            };

            event::ptr ret_event;
            if (!batch_mem_ptr && !split_les) {
                const size_t pair_count = token_num * static_cast<size_t>(max_topk);
                std::vector<uint32_t> routed(pair_count);
                scratch.topk_id->copy_to(stream, routed.data(), 0, 0, routed.size() * sizeof(uint32_t), true);
                const auto make_metadata = [&](size_t count) {
                    const auto layout = cldnn::layout({1, 1, 1, static_cast<int64_t>(count)}, ov::element::i32, format::bfyx);
                    return cur_net.get_engine().allocate_memory(layout, allocation_type::usm_host, false);
                };
                auto indices = make_metadata(pair_count);
                auto mask = make_metadata(pair_count);
                for (const auto& [first, last] : moe::plan_expert_waves(routed, _weight_provider->resident_capacity())) {
                    if (ret_event) {
                        stream.flush();
                        ret_event->wait();
                    }
                    const std::vector<uint32_t> wave(routed.begin() + first, routed.begin() + last);
                    const auto lease = _weight_provider->try_acquire_simultaneous(wave, get_routed_inputs(instance), get_slot_views(instance), stream);
                    OPENVINO_ASSERT(lease && lease->size() == wave.size(), "Cannot acquire batched GEMV wave slots");
                    std::vector<int32_t> slots(pair_count, 0), active(pair_count, 0);
                    for (size_t pair = first; pair < last; ++pair) {
                        slots[pair] = static_cast<int32_t>((*lease)[pair - first]);
                        active[pair] = 1;
                    }
                    indices->copy_from(stream, slots.data(), 0, 0, slots.size() * sizeof(int32_t), true);
                    mask->copy_from(stream, active.data(), 0, 0, active.size() * sizeof(int32_t), true);
                    ret_event = enqueue_pairs(ret_event ? std::vector<event::ptr>{ret_event} : events, indices, mask);
                }
                stream.flush();
                ret_event->wait();
                return exec_batched_gemv_reduce(ret_event, instance, scratch, token_num);
            }
#    ifdef OV_GPU_WITH_OCL_RT
            if (!split_les) {
                ret_event = enqueue_pairs(events, batch_mem_ptr, nullptr);
            } else {
                const size_t pair_count = token_num * static_cast<size_t>(max_topk);
                auto provider = std::dynamic_pointer_cast<moe::OffloadExpertWeightProvider>(_weight_provider);
                OPENVINO_ASSERT(provider, "Lookahead requires an offload provider");
                auto& prefetcher = _lookahead->prefetcher();
                prefetcher.rethrow_if_failed();
                std::vector<std::pair<size_t, size_t>> waves;
                if (token_num == 1) {
                    const size_t wave_capacity = std::min<size_t>(provider->resident_capacity(), max_topk);
                    for (size_t first = 0; first < pair_count; first += wave_capacity) {
                        waves.emplace_back(first, std::min(pair_count, first + wave_capacity));
                    }
                } else {
                    waves = moe::plan_expert_waves(experts, provider->resident_capacity());
                }
                const size_t wave_count = waves.size();
                const auto* trace = std::getenv("MOE_LES_WAVE_TRACE");
                if (token_num > 1 && trace && std::string_view(trace) == "1") {
                    std::ostringstream message;
                    message << "LES_MULTITOKEN_WAVES layer=" << instance.id() << " tokens=" << token_num << " pairs=" << pair_count
                            << " slots=" << provider->resident_capacity() << " waves=" << wave_count << '\n';
                    std::cerr << message.str();
                }
                const size_t metadata_count = wave_count * 3;
                auto& metadata_bank = _les_decode_metadata[_next_les_decode_metadata];
                _next_les_decode_metadata = (_next_les_decode_metadata + 1) % _les_decode_metadata.size();
                if (auto last_use = std::move(metadata_bank.last_use)) {
                    last_use->wait();
                }
                if (metadata_bank.buffers.size() < metadata_count) {
                    metadata_bank.buffers.resize(metadata_count);
                }
                try {
                    for (size_t wave = 0; wave < wave_count; ++wave) {
                        const auto first_pair = waves[wave].first;
                        const auto last_pair = waves[wave].second;
                        std::vector<uint32_t> wave_experts(experts.begin() + first_pair, experts.begin() + last_pair);
                        auto partition = [&] {
                            return provider->cache().partition_3way(
                                wave_experts,
                                [&] {
                                    return prefetcher.make_ready_event();
                                },
                                token_num == 1 && wave > 0);
                        }();
                        if (!partition) {
                            prefetcher.promote(*provider, wave_experts);
                            _lookahead->demand_partitioned(instance.id());
                            stream.flush();
                            if (ret_event) {
                                ret_event->wait();
                            }
                            prefetcher.drain();
                            partition = provider->cache().partition_3way(wave_experts, [&] {
                                return prefetcher.make_ready_event();
                            });
                        }
                        OPENVINO_ASSERT(partition, "Lookahead demand cannot reserve its wave slots");
                        if (wave == 0) {
                            _lookahead->demand_partitioned(instance.id());
                        }
                        std::vector<uint32_t> missing_ids;
                        for (const auto& load : partition->missing) {
                            missing_ids.push_back(load.expert_id);
                        }
                        auto demand_event = prefetcher.demand_async(*provider, missing_ids);
                        prefetcher.promote(*provider, wave_experts);
                        if (wave + 1 == wave_count) {
                            _lookahead->prefetch(&instance);
                        }
                        std::vector<int32_t> slots(pair_count, 0);
                        std::transform(partition->slots.begin(), partition->slots.end(), slots.begin() + first_pair, [](size_t slot) {
                            OPENVINO_ASSERT(slot <= static_cast<size_t>(std::numeric_limits<int32_t>::max()), "MoE slot ID exceeds int32_t range");
                            return static_cast<int32_t>(slot);
                        });
                        std::vector<int32_t> ready_mask(token_num * compute_experts, 0);
                        std::vector<int32_t> pending_mask(token_num * compute_experts, 0);
                        auto mask_index = [&](size_t pair) {
                            pair += first_pair;
                            return pair / max_topk * compute_experts + pair % max_topk;
                        };
                        for (auto pair : partition->ready_pairs) {
                            ready_mask[mask_index(pair)] = 1;
                        }
                        for (auto pair : partition->inflight_pairs) {
                            pending_mask[mask_index(pair)] = 1;
                        }
                        for (auto pair : partition->missing_pairs) {
                            pending_mask[mask_index(pair)] = 1;
                        }
                        if (_has_shared_expert && wave == 0) {
                            for (size_t token = 0; token < token_num; ++token) {
                                ready_mask[token * compute_experts + max_topk] = 1;
                            }
                        }
                        auto upload = [&](const std::vector<int32_t>& values, size_t index) {
                            auto& memory = metadata_bank.buffers[wave * 3 + index];
                            if (!memory || memory->size() != values.size() * sizeof(int32_t)) {
                                auto layout = cldnn::layout({1, 1, 1, static_cast<int64_t>(values.size())}, ov::element::i32, cldnn::format::bfyx);
                                memory = cur_net.get_engine().allocate_memory(layout, allocation_type::usm_host, false);
                            }
                            mem_lock<int32_t, mem_lock_type::write> metadata(memory, stream);
                            std::copy(values.begin(), values.end(), metadata.data());
                            return memory;
                        };
                        auto indices = upload(slots, 0);
                        auto ready_memory = upload(ready_mask, 1);
                        auto pending_memory = upload(pending_mask, 2);
                        auto dependencies = wave == 0 ? events : std::vector<event::ptr>{ret_event};
                        if (!partition->ready_pairs.empty() || (_has_shared_expert && wave == 0)) {
                            for (const auto& ready : partition->ready_events) {
                                ready->wait();
                            }
                            pass_a = true;
                            { ret_event = enqueue_pairs(dependencies, indices, ready_memory); }
                            dependencies = {ret_event};
                            stream.flush();
                        }
                        auto copy_events = partition->wait_events;
                        if (demand_event) {
                            copy_events.push_back(demand_event);
                        }
                        if (!partition->inflight_pairs.empty() || !partition->missing_pairs.empty()) {
                            for (const auto& copy : copy_events) {
                                copy->wait();
                            }
                            pass_a = false;
                            { ret_event = enqueue_pairs(dependencies, indices, pending_memory); }
                        }
                        provider->cache().unpin_all(ret_event);
                        stream.flush();
                    }
                    metadata_bank.last_use = ret_event;
                    ret = exec_batched_gemv_reduce(ret_event, instance, scratch, token_num);
                    auto complete = stream.enqueue_marker({ret}, true);
                    stream.flush();
                    return complete;
                } catch (...) {
                    prefetcher.cancel_all();
                    throw;
                }
            }

#    else
            ret_event = enqueue_pairs(events, batch_mem_ptr, nullptr);
#    endif
            ret = exec_batched_gemv_reduce(ret_event, instance, scratch, token_num);
        }
        return ret;
    }

    // Experts of a batched GEMV path: the topk ids, or their remapped slots once OTD leased them. nullptr if they
    // cannot all be leased at once.
    memory::ptr get_batched_gemv_expert_ids(cldnn::stream& stream,
                                            typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                            scratch_buffers& scratch,
                                            size_t token_num) {
        const size_t topk_count = token_num * instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config.top_k;
        bool needs_fallback = false;
        on_before_batched_gemv(stream, instance, scratch, topk_count, needs_fallback);
        if (needs_fallback) {
            return nullptr;
        }
        return scratch._expert_index_buffer ? scratch._expert_index_buffer : scratch.topk_id;
    }

#    ifdef OV_GPU_WITH_OCL_RT
    cldnn::event::ptr exec_split_onednn_waves(const std::vector<cldnn::event::ptr>& events,
                                              cldnn::stream& stream,
                                              typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                              scratch_buffers& scratch,
                                              const std::vector<uint32_t>& routed_experts,
                                              size_t token_num) {
        const auto desc = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = desc->_config;
        auto& engine = instance.get_network().get_engine();
        auto& dnn_stream = stream.get_onednn_stream();
        auto provider = std::dynamic_pointer_cast<moe::OffloadExpertWeightProvider>(_weight_provider);
        OPENVINO_ASSERT(provider, "LES waves require offloaded weights");
        auto& prefetcher = _lookahead->prefetcher();
        prefetcher.rethrow_if_failed();
        update_rt_params(instance);
        auto completion = stream.enqueue_marker(events, true);
        init_dnnl_weights(desc, engine, scratch.moe_fusion_wei_addr);
        const auto& buffers = instance.get_intermediates_memories();
        scratch.x = buffers[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
        scratch.gate = buffers[MOE_INTERNAL_BUFFER_GATE_OUTPUT];
        if (scratch.expert_masks.empty()) {
            prepare_expert_masks(instance, scratch, token_num);
        }
        expert_mask_cpu masks;
        masks.batch.resize(config.num_expert);
        masks.topk.resize(config.num_expert);
        for (size_t route = 0; route < routed_experts.size(); ++route) {
            const auto expert = routed_experts[route];
            masks.batch[expert].push_back(static_cast<int32_t>(route / config.top_k));
            masks.topk[expert].push_back(static_cast<int32_t>(route));
        }
        std::vector<uint32_t> experts;
        std::vector<size_t> expert_offsets(config.num_expert);
        std::vector<size_t> token_rows(token_num);
        std::vector<int32_t> order(routed_experts.size());
        size_t next_row = 0;
        for (size_t expert = 0; expert < config.num_expert; ++expert) {
            if (!masks.batch[expert].empty()) {
                experts.push_back(static_cast<uint32_t>(expert));
                expert_offsets[expert] = next_row;
                for (const auto token : masks.batch[expert]) {
                    order[token * config.top_k + token_rows[token]++] = static_cast<int32_t>(next_row++);
                }
            }
        }
        const auto capacity = provider->resident_capacity();
        const auto waves = moe::plan_expert_waves(experts, capacity);
        const auto* trace = std::getenv("MOE_LES_WAVE_TRACE");
        if (trace && std::string_view(trace) == "1") {
            std::ostringstream message;
            message << "LES_MULTITOKEN_WAVES layer=" << instance.id() << " tokens=" << token_num << " pairs=" << routed_experts.size() << " slots=" << capacity
                    << " waves=" << waves.size() << " backend=onednn\n";
            std::cerr << message.str();
        }
        const auto down_output = scratch.y;
        const auto down_type = down_output->get_layout().data_type;
        const size_t hidden_size = config.hidden_size;
        const size_t row_bytes = hidden_size * data_type_traits::size_of(down_type);
        try {
            for (size_t wave = 0; wave < waves.size(); ++wave) {
                const auto [first, last] = waves[wave];
                std::vector<uint32_t> wave_experts(experts.begin() + first, experts.begin() + last);
                auto partition = provider->cache().partition_3way(wave_experts, [&] {
                    return prefetcher.make_ready_event();
                });
                if (!partition) {
                    prefetcher.promote(*provider, wave_experts);
                    _lookahead->demand_partitioned(instance.id());
                    stream.flush();
                    completion->wait();
                    prefetcher.drain();
                    partition = provider->cache().partition_3way(wave_experts, [&] {
                        return prefetcher.make_ready_event();
                    });
                }
                OPENVINO_ASSERT(partition, "LES cannot reserve OneDNN wave slots");
                if (wave == 0) {
                    _lookahead->demand_partitioned(instance.id());
                }
                std::vector<uint32_t> missing;
                for (const auto& load : partition->missing) {
                    missing.push_back(load.expert_id);
                }
                auto demand = prefetcher.demand_async(*provider, missing);
                prefetcher.promote(*provider, wave_experts);
                if (wave + 1 == waves.size()) {
                    _lookahead->prefetch(&instance);
                }
                auto compute = [&](const std::vector<size_t>& pairs, const std::vector<event::ptr>& uploads) {
                    if (pairs.empty()) {
                        return;
                    }
                    for (const auto& upload : uploads) {
                        upload->wait();
                    }
                    for (auto pair : pairs) {
                        const auto expert = wave_experts[pair];
                        bind_expert_slot(expert, partition->slots[pair], instance, scratch.moe_fusion_wei_addr);
                        copy_expert_mask_to_gpu(stream, masks, expert, scratch.expert_masks[expert]);
                        const auto rows = masks.batch[expert].size();
                        const layout down_layout(ov::Shape{rows, hidden_size}, down_type, format::bfyx);
                        scratch.y = engine.create_subbuffer(*down_output, down_layout, expert_offsets[expert] * row_bytes);
                        completion = exec_resident_expert(completion, stream, instance, scratch, expert, static_cast<int>(rows));
                    }
                    stream.flush();
                };
                compute(partition->ready_pairs, partition->ready_events);
                auto pending = partition->inflight_pairs;
                pending.insert(pending.end(), partition->missing_pairs.begin(), partition->missing_pairs.end());
                auto uploads = partition->wait_events;
                if (demand) {
                    uploads.push_back(demand);
                }
                compute(pending, uploads);
                provider->cache().unpin_all(completion);
                stream.flush();
            }
            const auto& order_memory = buffers[MOE_INTERNAL_BUFFER_ROW_LUT];
            order_memory->copy_from(stream, order.data(), 0, 0, order.size() * sizeof(int32_t), true);
            scratch.y = down_output;
            completion = exec_batched_gemv_reduce(completion, instance, scratch, token_num, order_memory);
            if (_has_shared_expert) {
                completion->wait();
                init_shared_primitives(engine, scratch.moe_fusion_wei_addr, static_cast<int>(token_num));
                execute_shared_expert(dnn_stream,
                                      static_cast<int>(token_num),
                                      instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)),
                                      instance.output_memory_ptr(0),
                                      scratch);
            }
            on_after_exec_sync(stream);
            return stream.enqueue_marker({}, true);
        } catch (...) {
            prefetcher.cancel_all();
            throw;
        }
    }

    // Per-expert onednn loop for a batched GEMV step whose experts cannot all be leased at once, then the shared expert,
    // which the batched GEMV would have computed
#    endif
    cldnn::event::ptr exec_batched_gemv_fallback(const std::vector<cldnn::event::ptr>& events,
                                                 cldnn::stream& stream,
                                                 typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                                 scratch_buffers& scratch,
                                                 size_t token_num) {
        auto final_hidden_states_mem_ptr = instance.output_memory_ptr(0);
        final_hidden_states_mem_ptr->fill(stream, 0U);
        for (const auto& ev : events) {
            if (ev) {
                ev->wait();
            }
        }
        update_rt_params(instance);
        auto ret_event = exec_per_expert_onednn_linear(events, stream, instance, scratch);
        if (_has_shared_expert) {
            // The shared expert's down projection adds to the output: the in-order queue runs it after the experts
            init_shared_primitives(instance.get_network().get_engine(), scratch.moe_fusion_wei_addr, static_cast<int>(token_num));
            execute_shared_expert(stream.get_onednn_stream(),
                                  static_cast<int>(token_num),
                                  instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)),
                                  final_hidden_states_mem_ptr,
                                  scratch);
        }
        // Include the shared expert and all OneDNN work before returning the completion event
        on_after_exec_sync(stream);
        return ret_event;
    }

    // Per-token reduction of the batched GEMV paths: final[t] = sum(scratch.y[t * REDUCE_COUNT .. (t+1) * REDUCE_COUNT - 1])
    cldnn::event::ptr exec_batched_gemv_reduce(cldnn::event::ptr dep,
                                               typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                               scratch_buffers& scratch,
                                               size_t token_num,
                                               const memory::ptr& expert_order = {}) const {
        const auto& info = instance.get_impl_params()->get_device_info();
        const size_t subgroup_size = get_gemv_subgroup_size(*instance.get_impl_params());
        // The local size must divide hidden_size: drivers may reject non-uniform work-groups (-54).
        const size_t hidden_size = static_cast<size_t>(_hidden_size);
        size_t reduce_lws = std::min(static_cast<size_t>(info.max_work_group_size), size_t{1024}) / subgroup_size * subgroup_size;
        while (reduce_lws > 0 && hidden_size % reduce_lws != 0) {
            reduce_lws -= subgroup_size;
        }
        OPENVINO_ASSERT(reduce_lws > 0, "MoE mlp_reduce: hidden_size=", hidden_size, " is not a multiple of SUBGROUP_SIZE=", subgroup_size);
        std::vector<memory::ptr> inputs{scratch.y};
        if (expert_order) {
            inputs.push_back(expert_order);
        }
        return execute_stage({dep},
                             instance,
                             expert_order ? *mlp_reduce_expert_order : *mlp_reduce,
                             inputs,
                             {instance.output_memory_ptr(0)},
                             {token_num, hidden_size},
                             {1, reduce_lws},
                             instance.needs_completion_event());
    }

    // Batched GEMV path of u3 weights (moe_3gemm_int3.cl): gate/up GEMV with the gate activation fused, down GEMV
    // scaled by the routing weight, then the per-token reduction. The shared expert is one more slot per token.
    cldnn::event::ptr exec_int3_batched_gemv(const std::vector<cldnn::event::ptr>& events,
                                             typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                             scratch_buffers& scratch,
                                             size_t token_num) {
        auto& stream = instance.get_network().get_stream();
        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;
        _hidden_size = static_cast<int>(config.hidden_size);
        _intermediate_size = static_cast<int>(config.inter_size);

        auto expert_ids = get_batched_gemv_expert_ids(stream, instance, scratch, token_num);
        if (!expert_ids) {
            return exec_batched_gemv_fallback(events, stream, instance, scratch, token_num);
        }
        GPU_DEBUG_TRACE_DETAIL << "\nexec_int3_batched_gemv(): token_num=" << token_num << ", max_topk=" << config.top_k
                               << ", has_shared=" << _has_shared_expert << std::endl;

        const auto& wei = scratch.moe_fusion_wei_addr;
        const size_t pairs = token_num * (config.top_k + (_has_shared_expert ? 1 : 0));
        using Projection = MoE3GemmInt3Gemv::Projection;
        constexpr size_t simd = MoE3GemmInt3Gemv::SIMD;
        constexpr size_t sgn = MoE3GemmInt3Gemv::SGN;
        const auto gemv = [&](Projection proj, std::vector<memory::ptr> inputs, memory::ptr output, const std::vector<event::ptr>& deps) {
            const bool down = proj == Projection::DOWN;
            const size_t n = down ? config.hidden_size : config.inter_size;
            const size_t blocks = n / (sgn * int3_gemv_nbs[static_cast<size_t>(proj)]);
            return execute_stage(deps,
                                 instance,
                                 down ? *int3_gemv_down : *int3_gemv_gate_up,
                                 std::move(inputs),
                                 {output},
                                 {simd, sgn, pairs * blocks},
                                 {simd, sgn, 1});
        };

        const auto add_weights = [&](std::vector<memory::ptr>& inputs, int w, bool shared) {
            inputs.insert(inputs.end(), {shared ? wei.shared_weight[w] : wei.weight[w], shared ? wei.shared_scale[w] : wei.scale[w]});
            if (config.has_zp) {
                inputs.push_back(shared ? wei.shared_zp[w] : wei.zp[w]);
            }
        };

        // scratch.up = act(gate(x)) * up(x) for all (token, expert) pairs
        std::vector<memory::ptr> gate_up_inputs{expert_ids};
        add_weights(gate_up_inputs, 0, false);
        add_weights(gate_up_inputs, 1, false);
        if (_has_shared_expert) {
            add_weights(gate_up_inputs, 0, true);
            add_weights(gate_up_inputs, 1, true);
            gate_up_inputs.insert(gate_up_inputs.end(), {wei.shared_weight[3], scratch.routing_weights});  // shared_gate_out [token_num]
        }
        gate_up_inputs.push_back(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)));
        auto ret_event = gemv(Projection::GATE_UP, gate_up_inputs, scratch.up, events);

        // scratch.y = down(scratch.up) * routing_weight for all (token, expert) pairs
        std::vector<memory::ptr> down_inputs{expert_ids};
        add_weights(down_inputs, 2, false);
        if (_has_shared_expert) {
            add_weights(down_inputs, 2, true);
        }
        down_inputs.insert(down_inputs.end(), {scratch.up, scratch.topk_weights});
        if (_has_shared_expert) {
            down_inputs.push_back(scratch.routing_weights);  // shared_gate_in [token_num]
        }
        ret_event = gemv(Projection::DOWN, down_inputs, scratch.y, {ret_event});

        return exec_batched_gemv_reduce(ret_event, instance, scratch, token_num);
    }

    void update_rt_params(const primitive_inst& instance) override {
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<MoE3GemmRuntimeParams>();
        }
        update_stages_flags(instance);
    }

    void update(primitive_inst& inst, const kernel_impl_params& impl_params) override {
        PrimitiveImplOCL::update(inst, impl_params);
        inst.update_shape_info_tensor(impl_params);
        update_rt_params(inst);
    }

    struct onednn_kernel {
        onednn_linear up;
        onednn_linear gate;
        onednn_linear down;
    };
    struct PairHash {
        template <class T1, class T2>
        size_t operator()(const std::pair<T1, T2>& p) const {
            // Combine hash values of the pair elements
            return std::hash<T1>()(p.first) ^ std::hash<T2>()(p.second);
        }
    };

    using lru_cache_hash = LruCache<std::pair<int, int>, std::shared_ptr<onednn_kernel>, PairHash>;
    lru_cache_hash _kernels = lru_cache_hash(1024);

    // --- grouped GEMM kernel cache (one primitive set per total-token count) ---
    struct grouped_onednn_kernel {
        dnnl::matmul gate_prim;
        dnnl::matmul up_prim;
        dnnl::matmul down_prim;
        dnnl::matmul::primitive_desc gate_pd;
        dnnl::matmul::primitive_desc up_pd;
        dnnl::matmul::primitive_desc down_pd;
        dnnl::memory::desc gate_scale_md;
        dnnl::memory::desc up_scale_md;
        dnnl::memory::desc down_scale_md;
        dnnl::memory::desc gate_zp_md;
        dnnl::memory::desc up_zp_md;
        dnnl::memory::desc down_zp_md;
        std::array<bool, 3> has_zp{};
        // With dynamic quantization: the s8 activations come with per-group scales, [rows, groups] of the projection input
        dnnl::memory::desc gate_up_src_scale_md;
        dnnl::memory::desc down_src_scale_md;
        bool dyn_quan = false;
        // Post-ops fused into gate GEMM: eltwise(swish) + binary_mul(up_output)
        bool gate_has_post_ops = false;
        int gate_bin_po_idx = -1;  // index of binary post-op in gate's post_ops chain
        // DNNL_ARG_HINT_MAX_GROUP_SIZE host scalar, its value is updated in place before each execute
        dnnl::memory hint_mem;
        // Execute args of one GEMM. Building them costs several dnnl::memory objects (each one queries the USM
        // pointer type) per execute, so they are reused while all the buffer addresses they wrap stay the same:
        // src, dst, grouped offsets, weights, scales, zero points, binary post-op src, src scales.
        struct exec_args {
            std::array<const void*, 8> key{};
            std::unordered_map<int, dnnl::memory> args;
        };
        std::array<exec_args, 3> args;  // gate, up, down
    };
    using grouped_kernel_lru = LruCache<int, std::shared_ptr<grouped_onednn_kernel>>;
    grouped_kernel_lru _grouped_kernels{128};           // f16 src
    grouped_kernel_lru _grouped_kernels_dyn_quan{128};  // int8 src (MoE3GemmDynQuan)
    // Gate/up/down zero points shared by all the experts, passed to the grouped GEMM as host scalars (empty otherwise)
    std::array<dnnl::memory, 3> _grouped_zp_host_scalars;
    onednn_kernel& get_kernel(int n_token, int expert_no, typed_primitive_inst<moe_3gemm_fused_compressed>& instance) {
        // OTD: all slots have identical shape → cache by n_token only.
        // Non-OTD: cache by (n_token, expert_no) since each expert has fixed weight handles.
        if (_weight_provider->is_offloaded()) {
            if (!_kernels.has(std::make_pair(n_token, 0))) {
                auto kernel = create_kernel(n_token, expert_no, instance);
                _kernels.add(std::make_pair(n_token, 0), kernel);
                if (auto* perf = moe_otd::get_perf_counters()) {
                    perf->created_onednn_kernels.fetch_add(1, std::memory_order_relaxed);
                }
            }
            auto& kernel = *_kernels.get(std::make_pair(n_token, 0));
            // Patch weight memory handles for the current expert's LRU slot.
            // on_load_expert_weights already updated _dnnl_weights[expert_no] with
            // the correct slot offset, so copy those handles to the cached kernel.
            auto& dw = _dnnl_weights[expert_no];
            kernel.gate.weight = dw[0].weight;
            kernel.gate.scale = dw[0].scale;
            kernel.gate.zp = dw[0].zp;
            kernel.up.weight = dw[1].weight;
            kernel.up.scale = dw[1].scale;
            kernel.up.zp = dw[1].zp;
            kernel.down.weight = dw[2].weight;
            kernel.down.scale = dw[2].scale;
            kernel.down.zp = dw[2].zp;
            return kernel;
        }
        auto key = std::make_pair(n_token, expert_no);
        if (!_kernels.has(key)) {
            auto kernel = create_kernel(n_token, expert_no, instance);
            _kernels.add(key, kernel);
            if (auto* perf = moe_otd::get_perf_counters()) {
                perf->created_onednn_kernels.fetch_add(1, std::memory_order_relaxed);
            }
        }
        return *_kernels.get(key);
    }

    std::shared_ptr<onednn_kernel> create_kernel(int n_token, int expert_no, typed_primitive_inst<moe_3gemm_fused_compressed>& instance) {
        auto& cur_net = instance.get_network();
        auto& stream = cur_net.get_stream();
        auto& dnn_stream = stream.get_onednn_stream();
        auto hidden_states_layout_dt =
            convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES))->get_layout().data_type);

        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto gate_activation_algo = moe_activation_to_dnnl_algo(cur_moe->_config.activation_type);

        auto& dnnl_weights = _dnnl_weights[expert_no];
        auto kernel = std::make_shared<onednn_kernel>();

        // gate
        auto gate_weight_layout_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0))->get_layout().data_type);
        kernel->gate = onednn_linear::create(dnn_stream.get_engine(),
                                             hidden_states_layout_dt,
                                             gate_weight_layout_dt,
                                             n_token,
                                             dnnl_weights[0].ic,
                                             dnnl_weights[0].oc,
                                             dnnl_weights[0].ic_group_size,
                                             onednn_matmul::type::with_gate_act_bin_mul,
                                             dnnl_weights[0].weight,
                                             dnnl_weights[0].scale,
                                             dnnl_weights[0].zp,
                                             gate_activation_algo);

        // up
        auto up_weight_layout_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_1))->get_layout().data_type);
        kernel->up = onednn_linear::create(dnn_stream.get_engine(),
                                           hidden_states_layout_dt,
                                           up_weight_layout_dt,
                                           n_token,
                                           dnnl_weights[1].ic,
                                           dnnl_weights[1].oc,
                                           dnnl_weights[1].ic_group_size,
                                           onednn_matmul::type::none,
                                           dnnl_weights[1].weight,
                                           dnnl_weights[1].scale,
                                           dnnl_weights[1].zp);

        // down
        auto down_weight_layout_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_2))->get_layout().data_type);
        kernel->down = onednn_linear::create(dnn_stream.get_engine(),
                                             hidden_states_layout_dt,
                                             down_weight_layout_dt,
                                             n_token,
                                             dnnl_weights[2].ic,
                                             dnnl_weights[2].oc,
                                             dnnl_weights[2].ic_group_size,
                                             onednn_matmul::type::with_bin_mul_per_row,
                                             dnnl_weights[2].weight,
                                             dnnl_weights[2].scale,
                                             dnnl_weights[2].zp);
        return kernel;
    }

    // Build (and cache) three grouped dnnl::matmul primitives for gate/up/down.
    // One cache per src precision, keyed by total_tokens only — the per-request max_tokens_per_expert
    // dispatch hint is passed as a runtime argument (DNNL_ARG_HINT_MAX_GROUP_SIZE)
    // at execute() time, so no recompilation is needed when it changes.
    // dyn_quan: the src is int8 with per-group scales (MoE3GemmDynQuan).
    grouped_onednn_kernel& get_grouped_kernel(int total_tokens, bool dyn_quan, typed_primitive_inst<moe_3gemm_fused_compressed>& instance) {
        auto& cache = dyn_quan ? _grouped_kernels_dyn_quan : _grouped_kernels;
        if (cache.has(total_tokens)) {
            return *cache.get(total_tokens);
        }

        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = cur_moe->_config;
        auto& engine = instance.get_network().get_engine();
        auto& onednn_engine = engine.get_onednn_engine();

        // In OTD mode, weight buffer holds only resident_slot_count() slots, not full num_expert.
        int num_experts = get_num_grouped_experts(static_cast<int>(config.num_expert));
        auto a_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES))->get_layout().data_type);
        auto gw_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0))->get_layout().data_type);
        auto uw_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_1))->get_layout().data_type);
        auto dw_dt = convert_data_type(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_2))->get_layout().data_type);

        // Zero point presence and dtype are per GEMM: the dtype may differ from the weight dtype (u3 weights have u8 zp), and in
        // a mixed layer (u4 gate/up with u8 down, or asymmetric gate/up with symmetric down) from GEMM to GEMM.
        const std::array<MOE3GemmInputIndex, 3> zp_inputs{MOE3GemmInputIndex::ZP_0, MOE3GemmInputIndex::ZP_1, MOE3GemmInputIndex::ZP_2};
        std::array<bool, 3> has_zp{};
        std::array<dnnl::memory::data_type, 3> zp_dts{dnnl::memory::data_type::undef, dnnl::memory::data_type::undef, dnnl::memory::data_type::undef};
        for (size_t i = 0; i < zp_inputs.size(); i++) {
            const auto& zp_mem = instance.input_memory_ptr(static_cast<size_t>(zp_inputs[i]));
            has_zp[i] = gemm_has_zp(config.has_zp, zp_mem->get_layout());
            if (!has_zp[i]) {
                continue;
            }
            zp_dts[i] = convert_data_type(zp_mem->get_layout().data_type);
            // The zero points are constants, so a shared one is read to the host only once
            if (!_grouped_zp_host_scalars[i] && zp_mem->get_layout().count() == 1) {
                _grouped_zp_host_scalars[i] = make_host_scalar_zp(zp_mem, instance.get_network().get_stream());
            }
        }

        int K_gu = _hidden_size;        // K for gate / up
        int N_gu = _intermediate_size;  // N for gate / up
        int K_d = _intermediate_size;   // K for down
        int N_d = _hidden_size;         // N for down

        // Helper: create one grouped matmul prim-desc [total_tokens, K]*W[E,K,N]->[total_tokens,N]
        // Weights layout in memory is [E, N, K] (stored transposed), expressed as acb over dims {E,K,N}.
        auto make_pd = [&](int K, int N, int group_size, dnnl::memory::data_type w_dt, size_t gemm_idx, const dnnl::post_ops& post_ops) {
            dnnl::primitive_attr attr;
            attr.set_post_ops(post_ops);
            auto src_dt = a_dt;
            if (dyn_quan) {
                // per-row(0) x per-K-group(1)
                const auto proj = gemm_idx == 2 ? MoE3GemmDynQuan::Projection::DOWN : MoE3GemmDynQuan::Projection::GATE_UP;
                const auto act_group_size = static_cast<dnnl::memory::dim>(dyn_quan_group_sizes[static_cast<size_t>(proj)]);
                attr.set_scales(DNNL_ARG_SRC, (1 << 0) | (1 << 1), {1, act_group_size}, dnnl::memory::data_type::f16);
                src_dt = dnnl::memory::data_type::s8;
            } else {
                attr.set_fpmath_mode(dnnl::fpmath_mode::f16, true);
            }

            bool has_k_groups = (group_size < K);
            const bool zp_host_scalar = static_cast<bool>(_grouped_zp_host_scalars[gemm_idx]);
            if (has_k_groups) {
                // per-expert(0) x per-K-group(1) x per-N-channel(2)
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {group_size, 1}, dnnl::memory::data_type::f16);
                if (has_zp[gemm_idx] && !zp_host_scalar) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 1) | (1 << 2), {group_size, 1}, zp_dts[gemm_idx]);
                }
            } else {
                // per-expert(0) x per-N-channel(2), no K-grouping
                attr.set_scales(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2), {}, dnnl::memory::data_type::f16);
                if (has_zp[gemm_idx] && !zp_host_scalar) {
                    attr.set_zero_points(DNNL_ARG_WEIGHTS, (1 << 0) | (1 << 2), {}, zp_dts[gemm_idx]);
                }
            }
            if (zp_host_scalar) {
                attr.set_host_zero_point(DNNL_ARG_WEIGHTS, zp_dts[gemm_idx]);
            }

            // Grouped src/dst: tokens are grouped by expert along axis-0
            auto src_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, K}, src_dt, 0, num_experts, dnnl::memory::data_type::s32);
            auto dst_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, N}, a_dt, 0, num_experts, dnnl::memory::data_type::s32);
            // Weight: logical [E, K, N], physical layout acb -> stored as [E, N, K]
            auto w_md = dnnl::memory::desc(dnnl::memory::dims{num_experts, K, N}, w_dt, dnnl::memory::format_tag::acb);

            return dnnl::matmul::primitive_desc(onednn_engine, src_md, w_md, dst_md, attr);
        };

        // Helper: create scale/ZP memory descriptor for grouped weights
        auto make_quant_md = [&](int E, int K, int group_size, int N, dnnl::memory::data_type dt) {
            int num_k_groups = K / group_size;
            if (num_k_groups > 1) {
                return dnnl::memory::desc({E, num_k_groups, N}, dt, dnnl::memory::format_tag::abc);
            }
            return dnnl::memory::desc({E, N}, dt, dnnl::memory::format_tag::ab);
        };

        auto gk = std::make_shared<grouped_onednn_kernel>();
        gk->has_zp = has_zp;
        gk->dyn_quan = dyn_quan;
        if (dyn_quan) {
            for (auto proj : {MoE3GemmDynQuan::Projection::GATE_UP, MoE3GemmDynQuan::Projection::DOWN}) {
                auto& md = proj == MoE3GemmDynQuan::Projection::DOWN ? gk->down_src_scale_md : gk->gate_up_src_scale_md;
                md = dnnl::memory::desc({total_tokens, static_cast<dnnl::memory::dim>(dyn_quan_groups(proj))},
                                        dnnl::memory::data_type::f16,
                                        dnnl::memory::format_tag::ab);
            }
        }

        // Gate GEMM with fused eltwise(swish/gelu) + binary_mul(up_output) post-ops.
        // This eliminates the separate grouped_gemm_prefill_swiglu OCL kernel.
        // Execution order: up GEMM first, then gate GEMM with post-ops consuming up output.
        {
            // Post-ops: eltwise(activation) + binary_mul(up_output as grouped tensor)
            dnnl::post_ops gate_po;
            auto activation_algo = moe_activation_to_dnnl_algo(_activation_type);
            gate_po.append_eltwise(activation_algo, 1.0F, 0.0F);
            // binary_mul with grouped descriptor matching dst layout
            auto bin_md = dnnl::memory::desc::grouped(dnnl::memory::dims{total_tokens, N_gu}, a_dt, 0, num_experts, dnnl::memory::data_type::s32);
            gate_po.append_binary(dnnl::algorithm::binary_mul, bin_md);

            gk->gate_pd = make_pd(K_gu, N_gu, _gate_up_group_size, gw_dt, 0, gate_po);
            gk->gate_prim = dnnl::matmul(gk->gate_pd);
            gk->gate_has_post_ops = true;
            gk->gate_bin_po_idx = 1;  // eltwise is index 0, binary is index 1
        }
        gk->gate_scale_md = make_quant_md(num_experts, K_gu, _gate_up_group_size, N_gu, dnnl::memory::data_type::f16);
        if (has_zp[0]) {
            gk->gate_zp_md = make_quant_md(num_experts, K_gu, _gate_up_group_size, N_gu, zp_dts[0]);
        }

        gk->up_pd = make_pd(K_gu, N_gu, _gate_up_group_size, uw_dt, 1, dnnl::post_ops());
        gk->up_prim = dnnl::matmul(gk->up_pd);
        gk->up_scale_md = gk->gate_scale_md;
        if (has_zp[1]) {
            gk->up_zp_md = make_quant_md(num_experts, K_gu, _gate_up_group_size, N_gu, zp_dts[1]);
        }

        gk->down_pd = make_pd(K_d, N_d, _down_group_size, dw_dt, 2, dnnl::post_ops());
        gk->down_prim = dnnl::matmul(gk->down_pd);
        gk->down_scale_md = make_quant_md(num_experts, K_d, _down_group_size, N_d, dnnl::memory::data_type::f16);
        if (has_zp[2]) {
            gk->down_zp_md = make_quant_md(num_experts, K_d, _down_group_size, N_d, zp_dts[2]);
        }
        gk->hint_mem = dnnl::memory(dnnl::memory::desc::host_scalar(dnnl::memory::data_type::s32), int32_t{0});

        cache.add(total_tokens, gk);
        return *cache.get(total_tokens);
    }

    //  inputs 0 is hidden_states, inputs 1 is router_logits[num_tokens, NUM_EXPERTS=128]
    //  extra step Softmax_TopK is fused to give topk-id & router_weights
    //
    //     scratch.topk_id, scratch.full_router_weights = Softmax_TopK(router_logits)
    //
    //  generate expert_mask from topk-id
    //        expert_mask.batch[i][j] : j'th token index for i'th expert
    //        expert_mask.topk[i][j] : topk-output offset for j'th token for i'th expert, used to get weights
    //        expert_mask.pred_flag[i]: bool, if expert i can be skipped
    //
    //     scratch.x, scratch.routing_weights = gather(hidden_states, scratch.full_router_weights, expert_mask.batch, expert_mask.topk)
    //     scratch.y = MLP(scratch.x, .gate/up/down) * scratch.routing_weights
    //     scatter(final_hidden, scratch.y, expert_mask.batch)
    //
    cldnn::event::ptr exec_resident_expert(cldnn::event::ptr dependency,
                                           cldnn::stream& stream,
                                           typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                           scratch_buffers& scratch,
                                           size_t expert_no,
                                           int n_token,
                                           bool scatter_output = false) {
        auto& dnn_stream = stream.get_onednn_stream();
        auto& weights = _dnnl_weights[expert_no];
        auto& mask = scratch.expert_masks[expert_no];
        size_t local_size = 128;
        while (local_size >= 8 && _hidden_size % local_size != 0) {
            local_size /= 2;
        }
        OPENVINO_ASSERT(local_size >= 8, "Unsupported MoE hidden size: ", _hidden_size);
        auto& kernel = get_kernel(n_token, static_cast<int>(expert_no), instance);
        auto completion =
            execute_stage({dependency},
                          instance,
                          *gather,
                          {instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)), scratch.topk_weights, mask.batch, mask.topk},
                          {scratch.x, scratch.routing_weights},
                          {static_cast<size_t>(n_token), static_cast<size_t>(_hidden_size)},
                          {1, local_size},
                          instance.needs_completion_event());
        kernel.up.forward(dnn_stream,
                          n_token,
                          convert2dnnl(scratch.x, {n_token, weights[1].ic}, dnnl::memory::format_tag::ab),
                          convert2dnnl(scratch.up, {n_token, _intermediate_size}, dnnl::memory::format_tag::ab),
                          dnnl::memory());
        kernel.gate.forward(dnn_stream,
                            n_token,
                            convert2dnnl(scratch.x, {n_token, weights[0].ic}, dnnl::memory::format_tag::ab),
                            convert2dnnl(scratch.gate, {n_token, _intermediate_size}, dnnl::memory::format_tag::ab),
                            convert2dnnl(scratch.up, {n_token, _intermediate_size}, dnnl::memory::format_tag::ab));
        const auto top_k = static_cast<int64_t>(instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config.top_k);
        OPENVINO_ASSERT(n_token > 0 && n_token <= std::numeric_limits<int64_t>::max() / top_k, "MoE routing weights size overflow");
        kernel.down.forward(dnn_stream,
                            n_token,
                            convert2dnnl(scratch.gate, {n_token, _intermediate_size}, dnnl::memory::format_tag::ab),
                            convert2dnnl(scratch.y, {n_token, _hidden_size}, dnnl::memory::format_tag::ab),
                            convert2dnnl(scratch.routing_weights, {n_token * top_k}, dnnl::memory::format_tag::a));
        if (scatter_output) {
            return execute_stage({completion},
                                 instance,
                                 *scatter,
                                 {scratch.y, mask.batch},
                                 {instance.output_memory_ptr(0)},
                                 {static_cast<size_t>(n_token), static_cast<size_t>(_hidden_size)},
                                 {1, local_size},
                                 true);
        }
        return stream.enqueue_marker({}, true);
    }

    cldnn::event::ptr exec_per_expert_onednn_linear(const std::vector<cldnn::event::ptr>& events,
                                                    cldnn::stream& stream,
                                                    typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                                    scratch_buffers& scratch) {
        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = cur_moe->_config;
        auto& dnn_stream = stream.get_onednn_stream();
        cldnn::event::ptr result_event = nullptr;

        auto [hidden_states_mem_ptr, hidden_states_layout] = get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto& engine = instance.get_network().get_engine();
        init_dnnl_weights(cur_moe, engine, scratch.moe_fusion_wei_addr);

        // The OTD fallbacks of single-token steps get here without the gather scratch or the expert masks
        auto token_num = get_seq_len(hidden_states_layout);
        const auto& intermediates_memories = instance.get_intermediates_memories();
        scratch.x = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
        scratch.gate = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_OUTPUT];
        if (scratch.expert_masks.empty()) {
            prepare_expert_masks(instance, scratch, token_num);
        }

        // [batch, max_topk]
        auto topk_id_mem = scratch.topk_id;
        expert_mask_cpu expert_mask;
        get_expert_mask_from_gpu(config, topk_id_mem, stream, expert_mask, token_num);

        for (size_t expert_no = 0; expert_no < config.num_expert; expert_no++) {
            if (expert_no >= expert_mask.pred_flag.size()) {
                OPENVINO_THROW("expert_no=", expert_no, " is out of bounds");
            }
            auto can_skip_subgraph = expert_mask.pred_flag[expert_no] == 0;
            if (can_skip_subgraph) {
                continue;
            }

            on_load_expert_weights(expert_no, instance, scratch.moe_fusion_wei_addr, dnn_stream);

            // expert_mask
            expert_mask_gpu& expert_mask_mem = scratch.expert_masks[expert_no];
            copy_expert_mask_to_gpu(stream, expert_mask, expert_no, expert_mask_mem);

            auto n_token = static_cast<int>(expert_mask.batch[expert_no].size());
            result_event = exec_resident_expert(result_event, stream, instance, scratch, expert_no, n_token, true);
        }

        return result_event;
    }

    // Third prefill path: OneDNN grouped GEMM (one matmul call per GEMM layer, all experts together).
    // This avoids the per-expert loop of exec_per_expert_onednn_linear while keeping full weight-format
    // compatibility (quantized or fp16 weights).
    //
    //  gather_by_expert(hidden_states, topk_id) -> scratch.x          [total, hidden]
    //  grouped_matmul(scratch.x, W_gate)        -> scratch.gate       [total, inter]
    //  grouped_matmul(scratch.x, W_up)          -> scratch.up         [total, inter]
    //  silu(scratch.gate) * scratch.up          -> scratch.gate       [total, inter]
    //  grouped_matmul(scratch.gate, W_down)     -> scratch.y          [total, hidden]
    //  scatter_reduce(scratch.y, topk_weights, row_lut) -> output     [token_num, hidden]
    //
    // Note: "total" = token_num * max_topk, sorted by expert assignment.
    //
    // With dynamic quantization, the gate/up input is quantized to int8 once per token and its values and scales
    // gathered, and act(gate) * up quantized before down (MoE3GemmDynQuan). MoeGemmImpl::int3_grouped_gemm runs
    // the moe_3gemm_int3_gemm kernels instead of the grouped matmuls (exec_int3_grouped_gemm), with the SiLU in the
    // gate GEMM's epilogue.
    //
    cldnn::event::ptr exec_grouped_gemm_cpu_mask_gen(const std::vector<cldnn::event::ptr>& events,
                                                     cldnn::stream& stream,
                                                     typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                                     scratch_buffers& scratch,
                                                     MoeGemmImpl impl,
                                                     bool& used_prefill_waves) {
        OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("moe_3gemm_swiglu_opt_impl::exec_grouped_gemm_cpu_mask_gen"));

        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = cur_moe->_config;

        auto [hidden_states_mem_ptr, hidden_states_layout] = get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto token_num = get_seq_len(hidden_states_layout);
        auto batch_mem_ptr = scratch.topk_id;
        const auto& intermediates_memories = instance.get_intermediates_memories();

        OPENVINO_ASSERT(intermediates_memories.size() > MOE_INTERNAL_BUFFER_ROW_LUT,
                        "Grouped GEMM path requires buffer ",
                        MOE_INTERNAL_BUFFER_ROW_LUT,
                        " (ROW_LUT) but only ",
                        intermediates_memories.size(),
                        " buffers allocated. prefill_impl=",
                        static_cast<int>(prefill_impl));

        int num_total_experts = static_cast<int>(config.num_expert);
        int max_topk = static_cast<int>(config.top_k);
        int num_actually_used_experts = 0;

        // In OTD mode, the grouped descriptor dimension is resident_slot_count() (LRU slots)
        // rather than the full num_total_experts.
        int num_grouped_experts = get_num_grouped_experts(num_total_experts);

        // ----------------------------------------------------------------
        // Step 1: CPU mask generation (topk_id already flushed by caller)
        // ----------------------------------------------------------------
        cldnn::event::ptr ret_event = events.empty() ? nullptr : events[0];
        // Flat list of source token indices per expert – input for prefill_gather
        std::vector<int32_t> tokens_per_expert_cpu(token_num * max_topk, -1);
        // Per-activated-expert token counts, reduced to the OneDNN max-group-size dispatch hint
        std::vector<int32_t> tokens_lens_per_expert_cpu(num_grouped_experts, 0);
        // int32_t cumulative end-offsets per expert/slot for OneDNN grouped GEMM
        // offsets[e] = sum(n_0..n_e) = exclusive end of expert/slot e in the flat buffer.
        // This is the s32 format expected by dnnl::memory::desc::grouped().
        std::vector<int32_t> grouped_offsets_cpu(num_grouped_experts, 0);
        // Inverse of tokens_per_expert: row_lut[token * max_topk + k] is the gathered row that
        // holds that expert output, or -1 when the pair is unused. Filled by the mask loops below.
        std::vector<int32_t> row_lut_cpu(token_num * max_topk, -1);

        if (!build_grouped_mask_otd(stream,
                                    instance,
                                    scratch,
                                    batch_mem_ptr,
                                    token_num,
                                    max_topk,
                                    num_grouped_experts,
                                    tokens_per_expert_cpu,
                                    tokens_lens_per_expert_cpu,
                                    grouped_offsets_cpu,
                                    row_lut_cpu,
                                    num_actually_used_experts,
                                    events)) {
            if (_weight_provider->is_offloaded()) {
                if (!_has_shared_expert && token_num > batched_gemv_threshold) {
                    const auto is_u4 = [&](MOE3GemmInputIndex index) {
                        return instance.input_memory_ptr(static_cast<size_t>(index))->get_layout().data_type == data_types::u4;
                    };
                    if (is_u4(MOE3GemmInputIndex::WEIGHT_0) && is_u4(MOE3GemmInputIndex::WEIGHT_1) && is_u4(MOE3GemmInputIndex::WEIGHT_2)) {
                        used_prefill_waves = true;
                        return exec_grouped_prefill_waves(events, stream, instance, scratch, token_num);
                    }
                }
                // OTD: unique experts > capacity → explicit fallback to per-expert loop
                return exec_per_expert_onednn_linear(events, stream, instance, scratch);
            }
            // Non-OTD path: build mask from original expert IDs
            expert_mask_cpu expert_mask;
            get_expert_mask_from_gpu(config, batch_mem_ptr, stream, expert_mask, token_num);

            int tokens_iter = 0;
            int experts_iter = 0;
            int32_t running_offset = 0;
            for (int e = 0; e < num_total_experts; e++) {
                auto n = static_cast<int32_t>(expert_mask.batch[e].size());
                running_offset += n;
                grouped_offsets_cpu[e] = running_offset;  // exclusive end of expert e
                if (n > 0) {
                    tokens_lens_per_expert_cpu[experts_iter] = n;
                    ++experts_iter;
                    ++num_actually_used_experts;
                    for (size_t j = 0; j < expert_mask.batch[e].size(); j++) {
                        row_lut_cpu[expert_mask.topk[e][j]] = tokens_iter;
                        tokens_per_expert_cpu[tokens_iter++] = expert_mask.batch[e][j];
                    }
                }
            }
        }

        int total_gathered_tokens = static_cast<int>(token_num) * max_topk;

        intermediates_memories[MOE_INTERNAL_BUFFER_ROW_LUT]->copy_from(stream, row_lut_cpu.data(), 0, 0, row_lut_cpu.size() * sizeof(row_lut_cpu[0]), true);

        // Compute actual max tokens assigned to any single expert.
        int max_tokens_per_expert = 0;
        if (num_actually_used_experts > 0) {
            max_tokens_per_expert = *std::max_element(tokens_lens_per_expert_cpu.begin(), tokens_lens_per_expert_cpu.begin() + num_actually_used_experts);
        }

        GPU_DEBUG_TRACE_DETAIL << "\nexec_grouped_gemm_cpu_mask_gen: token_num=" << token_num << ", total_gathered_tokens=" << total_gathered_tokens
                               << ", max_tokens_per_expert=" << max_tokens_per_expert << ", num_actually_used_experts=" << num_actually_used_experts
                               << std::endl;

        // Upload metadata: token list for gather, end-offsets for OneDNN. row_lut was uploaded above.
        intermediates_memories[MOE_INTERNAL_BUFFER_TOKEN_IDX_PER_EXPERT]
            ->copy_from(stream, tokens_per_expert_cpu.data(), 0, 0, tokens_per_expert_cpu.size() * sizeof(tokens_per_expert_cpu[0]), true);
        intermediates_memories[MOE_INTERNAL_BUFFER_GROUPED_OFFSETS]
            ->copy_from(stream, grouped_offsets_cpu.data(), 0, 0, grouped_offsets_cpu.size() * sizeof(grouped_offsets_cpu[0]), true);
        size_t int3_tile_count = 0;
        if (impl == MoeGemmImpl::int3_grouped_gemm) {
            int3_tile_count = upload_int3_tiles(stream, instance, grouped_offsets_cpu);
        }

        return exec_grouped_gemm_core(ret_event, stream, instance, scratch, impl, max_tokens_per_expert, int3_tile_count);
    }

    // Tile list of the u3 expert GEMMs: {expert, first row} of every MoE3GemmInt3Gemm::TILE_ROWS-row tile that holds
    // rows, so the grid covers only experts with work. Returns the tile count.
    static size_t upload_int3_tiles(cldnn::stream& stream,
                                    typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                    const std::vector<int32_t>& grouped_offsets) {
        std::vector<int32_t> tiles;
        int32_t begin = 0;
        for (size_t e = 0; e < grouped_offsets.size(); ++e) {
            for (int32_t m0 = 0; m0 < grouped_offsets[e] - begin; m0 += static_cast<int32_t>(MoE3GemmInt3Gemm::TILE_ROWS)) {
                tiles.push_back(static_cast<int32_t>(e));
                tiles.push_back(m0);
            }
            begin = grouped_offsets[e];
        }
        auto tiles_mem = instance.get_intermediates_memories()[MOE_INTERNAL_BUFFER_INT3_TILES];
        OPENVINO_ASSERT(tiles.size() <= tiles_mem->count(), "moe_3gemm_swiglu_opt: ", tiles.size() / 2, " u3 expert tiles exceed the tile buffer");
        if (!tiles.empty()) {
            tiles_mem->copy_from(stream, tiles.data(), 0, 0, tiles.size() * sizeof(tiles[0]), true);
        }
        return tiles.size() / 2;
    }

    // The single quantization call site of both projections: input [rows, K] f16 to quantized (int8 [rows, K]) and
    // scales ([rows, groups])
    cldnn::event::ptr exec_dyn_quan_quantize(cldnn::event::ptr ret_event,
                                             typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                             MoE3GemmDynQuan::Projection proj,
                                             const memory::ptr& input,
                                             const memory::ptr& quantized,
                                             const memory::ptr& scales,
                                             size_t rows) const {
        constexpr size_t simd = MoE3GemmDynQuan::SIMD;
        const size_t groups = rows * dyn_quan_groups(proj);
        return execute_stage({ret_event},
                             instance,
                             proj == MoE3GemmDynQuan::Projection::DOWN ? *dyn_quan_quantize_down : *dyn_quan_quantize_gate_up,
                             {input},
                             {quantized, scales},
                             {groups * simd, 1, 1},
                             {simd, 1, 1});
    }

    // moe_gather_ref: copies the token row of each gathered row into output, rows sorted by expert
    cldnn::event::ptr exec_gather_rows(cldnn::event::ptr ret_event,
                                       typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                       Stage& stage,
                                       MoeGatherRows rows,
                                       const memory::ptr& input,
                                       const memory::ptr& output,
                                       int total_rows) const {
        auto& params = const_cast<RuntimeParams&>(*instance.get_impl_params());
        const auto block_size = get_vec_size(MoE3GemmSwigluPrefillGather::get_data_type(rows));
        const size_t gate_up_group_size = dyn_quan_group_sizes[static_cast<size_t>(MoE3GemmDynQuan::Projection::GATE_UP)];
        const size_t row_size = MoE3GemmSwigluPrefillGather::get_row_size(static_cast<size_t>(_hidden_size), rows, gate_up_group_size);
        auto [local_threads_count, batches_per_thread, unaligned_elements] = calc_thread_count(params, block_size, row_size);
        return execute_stage({ret_event},
                             instance,
                             stage,
                             {input, instance.get_intermediates_memories()[MOE_INTERNAL_BUFFER_TOKEN_IDX_PER_EXPERT]},
                             {output},
                             {static_cast<size_t>(total_rows) * local_threads_count, 1, 1},
                             {local_threads_count, 1, 1});
    }

    // Gate/up input of the grouped GEMM path, rows sorted by expert, in MOE_INTERNAL_BUFFER_GATE_UP_INPUT: the gathered
    // f16 hidden states or, with quantize, the hidden states quantized once per token and then their int8 values and
    // scales gathered (scales in MOE_INTERNAL_BUFFER_DQ_GEMM_INPUT_SCALES)
    cldnn::event::ptr exec_prefill_gather(cldnn::event::ptr ret_event,
                                          typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                          int total_rows,
                                          bool quantize) const {
        const auto& intermediates_memories = instance.get_intermediates_memories();
        auto hidden_states = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto gemm_input = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
        if (!quantize) {
            auto& gather = MoE3GemmSwigluPrefillGather::is_vector_aligned(*hidden_states) ? *grouped_gemm_prefill_gather_aligned : *grouped_gemm_prefill_gather;
            return exec_gather_rows(ret_event, instance, gather, MoeGatherRows::hidden_states, hidden_states, gemm_input, total_rows);
        }
        const auto token_num = get_seq_len(instance.get_impl_params()->input_layouts[static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)]);
        auto dq_hidden_states = intermediates_memories[MOE_INTERNAL_BUFFER_DQ_HIDDEN_STATES];
        auto dq_hidden_states_scales = intermediates_memories[MOE_INTERNAL_BUFFER_DQ_HIDDEN_STATES_SCALES];
        ret_event = exec_dyn_quan_quantize(ret_event,
                                           instance,
                                           MoE3GemmDynQuan::Projection::GATE_UP,
                                           hidden_states,
                                           dq_hidden_states,
                                           dq_hidden_states_scales,
                                           token_num);
        ret_event =
            exec_gather_rows(ret_event, instance, *dyn_quan_gather_hidden_states, MoeGatherRows::dq_hidden_states, dq_hidden_states, gemm_input, total_rows);
        return exec_gather_rows(ret_event,
                                instance,
                                *dyn_quan_gather_hidden_states_scales,
                                MoeGatherRows::dq_hidden_states_scales,
                                dq_hidden_states_scales,
                                intermediates_memories[MOE_INTERNAL_BUFFER_DQ_GEMM_INPUT_SCALES],
                                total_rows);
    }

    // Steps 2-5 on the dynamically quantized activations and the u3 GEMMs. Rows are sorted by expert, with the end
    // offsets in MOE_INTERNAL_BUFFER_GROUPED_OFFSETS and the tile_count row tiles in MOE_INTERNAL_BUFFER_INT3_TILES.
    cldnn::event::ptr exec_int3_grouped_gemm(cldnn::event::ptr ret_event,
                                             typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                             scratch_buffers& scratch,
                                             int total_rows,
                                             size_t tile_count) {
        constexpr size_t simd = MoE3GemmInt3Gemm::SIMD;
        constexpr size_t sg_m = MoE3GemmInt3Gemm::TILE_SG_M;
        const auto& intermediates_memories = instance.get_intermediates_memories();
        auto gemm_input = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
        auto gemm_input_scales = intermediates_memories[MOE_INTERNAL_BUFFER_DQ_GEMM_INPUT_SCALES];
        auto offsets = intermediates_memories[MOE_INTERNAL_BUFFER_GROUPED_OFFSETS];
        auto tiles = intermediates_memories[MOE_INTERNAL_BUFFER_INT3_TILES];
        const auto& wei = scratch.moe_fusion_wei_addr;
        const auto& impl_params = *instance.get_impl_params();

        // w: weight index (gate, up, down). The gate GEMM reads the up output for its act(gate) * up epilogue.
        const auto gemm = [&](int w, Stage& stage, memory::ptr output) {
            const auto n = static_cast<size_t>(w == 2 ? _hidden_size : _intermediate_size);
            const auto proj = w == 2 ? MoE3GemmInt3Gemm::Projection::DOWN : MoE3GemmInt3Gemm::Projection::GATE_UP;
            const auto nb = MoE3GemmInt3Gemm::get_tile_nb(impl_params.get_device_info(), proj, dyn_quan_group_sizes[static_cast<size_t>(proj)]);
            std::vector<memory::ptr> inputs{gemm_input, gemm_input_scales, wei.weight[w], wei.scale[w], wei.zp[w], offsets, tiles};
            if (w == 0) {
                inputs.push_back(scratch.up);
            }
            ret_event = execute_stage({ret_event}, instance, stage, inputs, {output}, {n / nb, tile_count * sg_m, 1}, {simd, sg_m, 1});
        };

        ret_event = exec_prefill_gather(ret_event, instance, total_rows, /*quantize=*/true);
        gemm(1, *int3_up, scratch.up);
        gemm(0, *int3_gate, scratch.gate);
        // Down input: act(gate) * up, which the gate GEMM wrote to scratch.gate
        ret_event = exec_dyn_quan_quantize(ret_event,
                                           instance,
                                           MoE3GemmDynQuan::Projection::DOWN,
                                           scratch.gate,
                                           gemm_input,
                                           gemm_input_scales,
                                           static_cast<size_t>(total_rows));
        gemm(2, *int3_down, scratch.y);
        return ret_event;
    }

    cldnn::event::ptr exec_grouped_prefill_waves(const std::vector<cldnn::event::ptr>& events,
                                                 cldnn::stream& stream,
                                                 typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                                 scratch_buffers& scratch,
                                                 size_t token_num) {
        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;
        const size_t pair_count = token_num * config.top_k;
        const size_t capacity = resident_slot_count();
        OPENVINO_ASSERT(capacity > 0, "Grouped MoE waves require resident slots");
        auto completion = stream.enqueue_marker(events, true);
        expert_mask_cpu masks;
        get_expert_mask_from_gpu(config, scratch.topk_id, stream, masks, token_num);
        std::vector<uint32_t> experts;
        for (size_t expert = 0; expert < config.num_expert; ++expert) {
            if (!masks.batch[expert].empty()) {
                experts.push_back(static_cast<uint32_t>(expert));
            }
        }
        const auto& buffers = instance.get_intermediates_memories();
        auto& engine = instance.get_network().get_engine();
        const auto down_output = scratch.y;
        const auto down_type = down_output->get_layout().data_type;
        const size_t hidden_size = config.hidden_size;
        std::vector<int32_t> row_lut(pair_count, -1);
        const size_t row_bytes = hidden_size * data_type_traits::size_of(down_type);
        const size_t tail_start = experts.size() / capacity * capacity;
        size_t tail_rows = 0;
        for (size_t index = tail_start; index < experts.size(); ++index) {
            tail_rows += masks.batch[experts[index]].size();
        }
        const bool pad_tail = tail_rows > 0 && tail_rows < capacity && pair_count >= config.num_expert;
        size_t saved_rows = 0;
        for (size_t offset = 0; offset < experts.size(); offset += capacity) {
            size_t first = offset;
            if (pad_tail) {
                first = offset == 0 ? tail_start : offset - capacity;
            }
            const size_t last = std::min(first + capacity, experts.size());
            std::vector<uint32_t> wave(experts.begin() + first, experts.begin() + last);
            auto lease = _weight_provider->try_acquire_simultaneous(wave, get_routed_inputs(instance), get_slot_views(instance), stream);
            OPENVINO_ASSERT(lease && lease->size() == wave.size(), "Cannot acquire bounded grouped MoE wave");
            std::vector<std::vector<int32_t>> slot_tokens(capacity), slot_topk(capacity);
            for (size_t index = 0; index < wave.size(); ++index) {
                const size_t slot = static_cast<size_t>((*lease)[index]);
                OPENVINO_ASSERT(slot < capacity, "Invalid grouped MoE wave slot");
                slot_tokens[slot] = masks.batch[wave[index]];
                slot_topk[slot] = masks.topk[wave[index]];
            }
            std::vector<int32_t> tokens, offsets(capacity, 0);
            int maximum_rows = 0;
            for (size_t slot = 0; slot < capacity; ++slot) {
                maximum_rows = std::max(maximum_rows, static_cast<int>(slot_tokens[slot].size()));
                for (size_t row = 0; row < slot_tokens[slot].size(); ++row) {
                    const size_t pair = static_cast<size_t>(slot_topk[slot][row]);
                    OPENVINO_ASSERT(pair < row_lut.size() && row_lut[pair] == -1, "Invalid grouped MoE wave row map");
                    row_lut[pair] = static_cast<int32_t>(saved_rows + tokens.size());
                    tokens.push_back(slot_tokens[slot][row]);
                }
                offsets[slot] = static_cast<int32_t>(tokens.size());
            }
            const size_t wave_rows = tokens.size();
            OPENVINO_ASSERT(wave_rows > 0 && saved_rows + wave_rows <= pair_count, "Invalid grouped MoE wave size");
            if (pad_tail && first == tail_start) {
                const auto last_slot = std::lower_bound(offsets.begin(), offsets.end(), static_cast<int32_t>(wave_rows));
                const int32_t slot_begin = last_slot == offsets.begin() ? 0 : *std::prev(last_slot);
                maximum_rows = std::max(maximum_rows, static_cast<int>(capacity) - slot_begin);
                const auto padding_token = tokens.back();
                tokens.resize(capacity, padding_token);
                std::fill(last_slot, offsets.end(), static_cast<int32_t>(capacity));
            }
            buffers[MOE_INTERNAL_BUFFER_TOKEN_IDX_PER_EXPERT]->copy_from(stream, tokens.data(), 0, 0, tokens.size() * sizeof(int32_t), true);
            buffers[MOE_INTERNAL_BUFFER_GROUPED_OFFSETS]->copy_from(stream, offsets.data(), 0, 0, offsets.size() * sizeof(int32_t), true);
            set_otd_weight_pointers(instance, scratch);
            const layout down_layout(ov::Shape{tokens.size(), hidden_size}, down_type, format::bfyx);
            scratch.y = engine.create_subbuffer(*down_output, down_layout, saved_rows * row_bytes);
            completion =
                exec_grouped_gemm_core(completion, stream, instance, scratch, MoeGemmImpl::grouped_gemm, maximum_rows, 0, static_cast<int>(tokens.size()));
            saved_rows += wave_rows;
        }
        OPENVINO_ASSERT(saved_rows == pair_count && std::find(row_lut.begin(), row_lut.end(), -1) == row_lut.end(), "Incomplete grouped MoE wave output");
        buffers[MOE_INTERNAL_BUFFER_ROW_LUT]->copy_from(stream, row_lut.data(), 0, 0, row_lut.size() * sizeof(int32_t), true);
        auto [local_threads, batches_per_thread, unused] = calc_thread_count(const_cast<RuntimeParams&>(*instance.get_impl_params()), 4, _hidden_size);
        scratch.y = down_output;
        return execute_stage({completion},
                             instance,
                             *prefill_scatter_reduce_row_lut,
                             {down_output, scratch.topk_weights, buffers[MOE_INTERNAL_BUFFER_ROW_LUT]},
                             {instance.output_memory_ptr(0)},
                             {token_num * local_threads, 1, 1},
                             {local_threads, 1, 1},
                             true);
    }

    // Steps 2-6 of the grouped GEMM path. Expects the gather token list, the grouped end-offsets and row_lut
    // in the internal buffers, written by the CPU (exec_grouped_gemm_cpu_mask_gen) or GPU (exec_grouped_gemm_gpu_mask_gen) mask gen.
    // The int3_tile_count tiles of the u3 GEMMs are in MOE_INTERNAL_BUFFER_INT3_TILES too.
    cldnn::event::ptr exec_grouped_gemm_core(cldnn::event::ptr ret_event,
                                             cldnn::stream& stream,
                                             typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                             scratch_buffers& scratch,
                                             MoeGemmImpl impl,
                                             int max_tokens_per_expert,
                                             size_t int3_tile_count = 0,
                                             int wave_rows = 0) {
        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;

        auto [hidden_states_mem_ptr, hidden_states_layout] = get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto token_num = get_seq_len(hidden_states_layout);
        const auto& intermediates_memories = instance.get_intermediates_memories();
        int total_gathered_tokens = wave_rows > 0 ? wave_rows : static_cast<int>(token_num) * static_cast<int>(config.top_k);

        if (impl == MoeGemmImpl::int3_grouped_gemm) {
            ret_event = exec_int3_grouped_gemm(ret_event, instance, scratch, total_gathered_tokens, int3_tile_count);
        } else {
            ret_event = exec_onednn_grouped_gemm(ret_event, stream, instance, scratch, impl, total_gathered_tokens, max_tokens_per_expert);
        }
        if (wave_rows > 0) {
            return ret_event;
        }

        // ----------------------------------------------------------------
        // Step 6: scatter_reduce – weighted accumulate into output
        // ----------------------------------------------------------------
        {
            auto [local_threads_count, batches_per_thread, _unused] =
                calc_thread_count(const_cast<RuntimeParams&>(*instance.get_impl_params()), 4, _hidden_size);

            ret_event = execute_stage(
                {ret_event},
                instance,
                *prefill_scatter_reduce_row_lut,
                {intermediates_memories[MOE_INTERNAL_BUFFER_DOWN_OUTPUT], scratch.topk_weights, intermediates_memories[MOE_INTERNAL_BUFFER_ROW_LUT]},
                {instance.output_memory_ptr(0)},
                {token_num * local_threads_count, 1, 1},
                {local_threads_count, 1, 1},
                true /*needs_completion_event*/);
        }

        return ret_event;
    }

    // Steps 2-5 on OneDNN grouped GEMM: gather, gate, up, SiLU, down. Above dyn_quan_threshold tokens, where
    // onednn_dyn_quan allows it, the gate/up and the down inputs are quantized to int8 by MoE3GemmDynQuan.
    cldnn::event::ptr exec_onednn_grouped_gemm(cldnn::event::ptr ret_event,
                                               cldnn::stream& stream,
                                               typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                               scratch_buffers& scratch,
                                               MoeGemmImpl impl,
                                               int total_gathered_tokens,
                                               int max_tokens_per_expert) {
        auto& dnn_stream = stream.get_onednn_stream();
        const auto& intermediates_memories = instance.get_intermediates_memories();
        auto hidden_states_layout = instance.get_impl_params()->input_layouts[static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)];
        const bool dyn_quan = uses_dyn_quan(impl, get_seq_len(hidden_states_layout));

        // ----------------------------------------------------------------
        // Step 2: GPU gather – reorder input tokens sorted by expert
        // ----------------------------------------------------------------
        ret_event = exec_prefill_gather(ret_event, instance, total_gathered_tokens, dyn_quan);

        // In OTD mode, ensure gather OCL kernel completes before OneDNN reads scratch.x.
        // Non-OTD relies on the in-order queue's implicit ordering.
        on_before_grouped_gather(stream);

        // ----------------------------------------------------------------
        // Steps 3-5: OneDNN grouped GEMM – gate, up, SiLU, down
        // ----------------------------------------------------------------
        auto& gk = get_grouped_kernel(total_gathered_tokens, dyn_quan, instance);
        auto row_offsets = intermediates_memories[MOE_INTERNAL_BUFFER_GROUPED_OFFSETS];

        // Runtime dispatch hint: actual max tokens assigned to any single expert.
        // Passed as DNNL_ARG_HINT_MAX_GROUP_SIZE to each grouped matmul execute(),
        // allowing the kernel to reduce per-expert workgroup dispatch without
        // recompiling the primitive.
        // The value is read on the host at execute(), so updating it in place does not affect GEMMs already submitted.
        gk.hint_mem.set_host_scalar_value(static_cast<int32_t>(max_tokens_per_expert));
        const auto& wei = scratch.moe_fusion_wei_addr;

        // One grouped GEMM [total, K] * W[E,K,N] -> [total, N]. The execute args are rebuilt only when a wrapped buffer
        // address changes, which for decode happens only on the first call.
        auto exec_gemm = [&](size_t gemm_idx,
                             dnnl::matmul& prim,
                             const dnnl::matmul::primitive_desc& pd,
                             const memory::ptr& src,
                             const memory::ptr& dst,
                             const dnnl::memory::desc& scale_md,
                             const dnnl::memory::desc& zp_md,
                             const memory::ptr& bin_src,
                             const memory::ptr& src_scales,
                             const dnnl::memory::desc& src_scale_md) {
            const auto& host_zp = _grouped_zp_host_scalars[gemm_idx];
            const bool device_zp = gk.has_zp[gemm_idx] && !host_zp;
            auto& cache = gk.args[gemm_idx];
            const std::array<const void*, 8> key{src->buffer_ptr(),
                                                 dst->buffer_ptr(),
                                                 row_offsets->buffer_ptr(),
                                                 wei.weight[gemm_idx]->buffer_ptr(),
                                                 wei.scale[gemm_idx]->buffer_ptr(),
                                                 device_zp ? wei.zp[gemm_idx]->buffer_ptr() : nullptr,
                                                 bin_src ? bin_src->buffer_ptr() : nullptr,
                                                 src_scales ? src_scales->buffer_ptr() : nullptr};
            if (cache.args.empty() || cache.key != key) {
                cache.args = {{DNNL_ARG_SRC, src->get_onednn_grouped_memory(pd.src_desc(), *row_offsets)},
                              {DNNL_ARG_WEIGHTS, wei.weight[gemm_idx]->get_onednn_memory(pd.weights_desc())},
                              {DNNL_ARG_DST, dst->get_onednn_grouped_memory(pd.dst_desc(), *row_offsets)},
                              {DNNL_ARG_ATTR_SCALES | DNNL_ARG_WEIGHTS, wei.scale[gemm_idx]->get_onednn_memory(scale_md)},
                              {DNNL_ARG_HINT_MAX_GROUP_SIZE, gk.hint_mem}};
                if (gk.has_zp[gemm_idx]) {
                    cache.args.insert({DNNL_ARG_ATTR_ZERO_POINTS | DNNL_ARG_WEIGHTS, device_zp ? wei.zp[gemm_idx]->get_onednn_memory(zp_md) : host_zp});
                }
                if (src_scales) {
                    cache.args.insert({DNNL_ARG_ATTR_SCALES | DNNL_ARG_SRC, src_scales->get_onednn_memory(src_scale_md)});
                }
                if (bin_src) {
                    // binary post-op input: grouped memory with the same layout as dst
                    cache.args.insert(
                        {DNNL_ARG_ATTR_MULTIPLE_POST_OP(gk.gate_bin_po_idx) | DNNL_ARG_SRC_1, bin_src->get_onednn_grouped_memory(pd.dst_desc(), *row_offsets)});
                }
                cache.key = key;
            }
            prim.execute(dnn_stream, cache.args);
        };

        // With post-ops fused: eltwise(swish/gelu) + binary_mul(up_output)
        // Execution order: up first (to produce binary input), then gate with fused activation+multiply.
        // This eliminates the separate grouped_gemm_prefill_swiglu OCL kernel launch.

        if (dyn_quan) {
            // The int8 rows and their scales hold the gate/up input, then the down input
            auto gemm_input = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
            auto gemm_input_scales = intermediates_memories[MOE_INTERNAL_BUFFER_DQ_GEMM_INPUT_SCALES];
            exec_gemm(1, gk.up_prim, gk.up_pd, gemm_input, scratch.up, gk.up_scale_md, gk.up_zp_md, nullptr, gemm_input_scales, gk.gate_up_src_scale_md);
            exec_gemm(0,
                      gk.gate_prim,
                      gk.gate_pd,
                      gemm_input,
                      scratch.gate,
                      gk.gate_scale_md,
                      gk.gate_zp_md,
                      scratch.up,
                      gemm_input_scales,
                      gk.gate_up_src_scale_md);
            on_after_grouped_gemm(stream);
            // Down input: act(gate) * up, which the gate GEMM wrote to scratch.gate
            ret_event = exec_dyn_quan_quantize(ret_event,
                                               instance,
                                               MoE3GemmDynQuan::Projection::DOWN,
                                               scratch.gate,
                                               gemm_input,
                                               gemm_input_scales,
                                               static_cast<size_t>(total_gathered_tokens));
            on_before_grouped_gather(stream);
            exec_gemm(2, gk.down_prim, gk.down_pd, gemm_input, scratch.y, gk.down_scale_md, gk.down_zp_md, nullptr, gemm_input_scales, gk.down_src_scale_md);
            on_after_grouped_gemm(stream);
            return ret_event;
        }

        // up GEMM: [total, hidden] * W_up[E,hidden,inter] -> [total, inter]
        exec_gemm(1, gk.up_prim, gk.up_pd, scratch.x, scratch.up, gk.up_scale_md, gk.up_zp_md, nullptr, nullptr, {});

        // gate GEMM with fused post-ops: gate_output = activation(X * W_gate) * up_output
        // Result written to scratch.gate, ready for down GEMM.
        exec_gemm(0, gk.gate_prim, gk.gate_pd, scratch.x, scratch.gate, gk.gate_scale_md, gk.gate_zp_md, scratch.up, nullptr, {});

        // down GEMM: [total, inter] * W_down[E,inter,hidden] -> [total, hidden]
        exec_gemm(2, gk.down_prim, gk.down_pd, scratch.gate, scratch.y, gk.down_scale_md, gk.down_zp_md, nullptr, nullptr, {});

        // Ensure all grouped GEMMs complete before scatter_reduce (OTD sync)
        on_after_grouped_gemm(stream);
        return ret_event;
    }

    // Grouped GEMM with GPU mask gen, used for single-token decode. The GPU mask gen writes the gather token list,
    // the grouped end-offsets, row_lut and, for the u3 GEMMs, the row tiles straight into the internal buffers, so
    // unlike the host mask gen of exec_grouped_gemm_cpu_mask_gen there is no host round-trip.
    cldnn::event::ptr exec_grouped_gemm_gpu_mask_gen(const std::vector<cldnn::event::ptr>& events,
                                                     cldnn::stream& stream,
                                                     typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                                     scratch_buffers& scratch,
                                                     MoeGemmImpl impl) {
        OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("moe_3gemm_swiglu_opt_impl::exec_grouped_gemm_gpu_mask_gen"));

        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;
        auto [hidden_states_mem_ptr, hidden_states_layout] = get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto token_num = get_seq_len(hidden_states_layout);
        const auto& intermediates_memories = instance.get_intermediates_memories();

        const auto num_total_experts = static_cast<size_t>(config.num_expert);
        const auto max_wgs = instance.get_impl_params()->get_device_info().max_work_group_size;
        OPENVINO_ASSERT(num_total_experts <= max_wgs,
                        "GPU mask gen runs one work-item per expert: num_expert=",
                        num_total_experts,
                        " exceeds max work-group size ",
                        max_wgs);
        std::vector<memory::ptr> outputs{intermediates_memories[MOE_INTERNAL_BUFFER_TOKEN_IDX_PER_EXPERT],
                                         intermediates_memories[MOE_INTERNAL_BUFFER_GROUPED_OFFSETS],
                                         intermediates_memories[MOE_INTERNAL_BUFFER_ACTIVATED_EXPERT_IDS],
                                         intermediates_memories[MOE_INTERNAL_BUFFER_TOKEN_LEN_PER_ACTIVATED_EXPERT],
                                         intermediates_memories[MOE_INTERNAL_BUFFER_ACTUAL_USED_EXPERT_NUM],
                                         intermediates_memories[MOE_INTERNAL_BUFFER_ROW_LUT]};
        if (uses_int3_gemm()) {
            outputs.push_back(intermediates_memories[MOE_INTERNAL_BUFFER_INT3_TILES]);
        }
        auto ret_event = execute_stage(events,
                                       instance,
                                       uses_int3_gemm() ? *int3_grouped_gemm_mask_gen : *grouped_gemm_mask_gen,
                                       {scratch.topk_id},
                                       outputs,
                                       {num_total_experts, 1, 1},
                                       {num_total_experts, 1, 1},
                                       false,
                                       {static_cast<int>(token_num)});
        // The tile list is padded to its upper bound, which is exact for one token: one tile per selected expert
        const size_t int3_tile_count =
            impl == MoeGemmImpl::int3_grouped_gemm ? MoE3GemmInt3Gemm::get_max_tiles(num_total_experts, token_num * static_cast<size_t>(config.top_k)) : 0;
        return exec_grouped_gemm_core(ret_event, stream, instance, scratch, impl, static_cast<int>(token_num), int3_tile_count);
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& ins) override {
#    ifdef OV_GPU_WITH_OCL_RT
        auto& network = ins.get_network();
        if (!_lookahead) {
            _lookahead = moe::LookaheadRegistry::acquire(network);
        }
        if (!_lookahead || !_weight_provider->is_offloaded()) {
            return execute_impl(events, ins);
        }
        try {
            _lookahead->recover();
            _lookahead->prefetcher().rethrow_if_failed();
            auto* context = _lookahead.get();
            auto& instance = reinterpret_cast<typed_primitive_inst<moe_3gemm_fused_compressed>&>(ins);
            if (_les_owner != context) {
                _lookahead->claim_otd_weight_buffers(get_routed_inputs(instance));
                _weight_provider = _weight_provider->clone();
                _les_owner = context;
            }
            bind_weights_on_first_exec(instance);
            _weight_provider->configure_routed_views(get_routed_inputs(instance), get_slot_views(instance));
            _weight_provider = _lookahead->bind(ins.id(), _weight_provider);
            _lookahead->update_previous(ins.id(), instance.input_memory_ptr(0), events);
            return execute_impl(events, ins);
        } catch (...) {
            _lookahead->prefetcher().cancel_all();
            throw;
        }
#    else
        const auto& config = ins.get_network().get_config();
        if (config.get_moe_lookahead_prefetch() && config.get_offload_ratio() > 0) {
            OPENVINO_THROW("LES lookahead prefetch requires the OpenCL runtime");
        }
        return execute_impl(events, ins);
#    endif
    }

#    ifdef OV_GPU_WITH_OCL_RT
    void enqueue_lookahead_prediction(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance, size_t tokens) {
        if (_lookahead) {
            auto& stream = instance.get_network().get_stream();
            auto hidden = instance.input_memory_ptr(0);
            const auto& layout = hidden->get_layout();
            if (layout.data_type == data_types::f16 && layout.format == format::bfyx && layout.count() == tokens * layout.get_shape().back() &&
                layout.get_linear_size() == layout.count()) {
                _lookahead->enter(instance.id());
                const auto* next_layer = _lookahead->get_next_layer(&instance);
                if (!next_layer || _lookahead->has_no_speculative_slots(next_layer->moe_inst->id())) {
                    return;
                }
                if (_lookahead->cpu_predictor_enabled()) {
                    const auto& dep = instance.dependencies().at(0).first;
                    const auto& hidden_ready = dep->get_impl_params()->out_event;
                    if (hidden_ready && _lookahead->predict(*next_layer, hidden, nullptr, hidden_ready)) {
                        return;
                    }
                }
                auto ready = stream.enqueue_marker(events, true);
                _lookahead->predict(*next_layer, hidden, ready);
                stream.enqueue_barrier({stream.enqueue_marker({}, true)});
            }
        }
    }

#    endif
    cldnn::event::ptr execute_impl(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& ins) {
        OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("moe_3gemm_swiglu_opt_impl::execute"));
        auto& instance = reinterpret_cast<typed_primitive_inst<moe_3gemm_fused_compressed>&>(ins);
        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = cur_moe->_config;
        auto& cur_net = instance.get_network();
        auto& stream = cur_net.get_stream();

        OPENVINO_ASSERT(_weight_provider, "expert weight provider not initialized");

        cldnn::event::ptr ret_env = nullptr;
        _has_shared_expert = (config.num_shared_expert > 0);

        if (_has_shared_expert) {
            if (config.num_shared_expert > 1) {
                OPENVINO_THROW("num_shared_expert=", config.num_shared_expert, " is not supported yet, only support 0 or 1");
            }
            auto shared_expert_weight_layout = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT))->get_layout();
            auto hidden_size = static_cast<int>(cur_moe->_config.hidden_size);
            _shared_intermediate_size = static_cast<int>(shared_expert_weight_layout.count() / hidden_size);
            OPENVINO_ASSERT(_shared_intermediate_size == _intermediate_size, "Shared expert _intermediate_size should be same with moe experts");
        }

        auto [hidden_states_mem_ptr, hidden_states_layout] = get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        size_t token_num = get_seq_len(hidden_states_layout);

        bind_weights_on_first_exec(instance);

        scratch_buffers scratch;
        prepare_internal_buffers(instance, scratch, token_num);
        kernel_dump_info.clear_entries();

        // Batched GEMV: for small token counts (including single token, MTP/speculative decoding),
        // use optimized GEMV kernels with batch dimension. Avoids gather/scatter overhead.
        const MoeGemmImpl impl = select_impl(token_num);
#    ifdef OV_GPU_WITH_OCL_RT
        const bool predict = _lookahead && impl == MoeGemmImpl::batched_gemv && _lookahead->prediction_enabled(ins.id(), token_num);
        if (_lookahead && !predict) {
            _lookahead->pause_for_prefill();
        }
#    else
        const bool predict = false;
#    endif
        if (impl == MoeGemmImpl::batched_gemv) {
            return exec_batched_gemv(events, instance, scratch, token_num, predict);
        }
        if (impl == MoeGemmImpl::int3_batched_gemv) {
            return exec_int3_batched_gemv(events, instance, scratch, token_num);
        }

        auto final_hidden_states_mem_ptr = instance.output_memory_ptr(0);
        // Pre-zero output buffer for paths that accumulate into it.
        // The per-expert onednn loop uses index_add (accumulates into output).
        // The grouped_gemm scatter_reduce writes all token positions atomically
        // and does not require pre-zeroing — except in OTD mode where the
        // fallback to exec_per_expert_onednn_linear (when unique_experts > lru slots)
        // also accumulates via index_add.
        if (should_pre_zero_output()) {
            final_hidden_states_mem_ptr->fill(stream, 0U);
        }
        const bool use_gpu_mask_gen = should_use_gpu_mask_gen(impl, token_num);
        if (!use_gpu_mask_gen) {
            // Wait for input events (topk produced upstream by MoERouterFused)
            for (const auto& ev : events) {
                if (ev) {
                    ev->wait();
                }
            }
        }

        GPU_DEBUG_TRACE_DETAIL << "\nMoE3GemmFusedCompressed exec(): token_num=" << token_num << ", max_topk=" << static_cast<int>(config.top_k)
                               << ", impl=" << static_cast<int>(impl) << std::endl;
        update_rt_params(instance);
        if (is_grouped_gemm(impl)) {
            bool used_prefill_waves = false;
            ret_env = use_gpu_mask_gen ? exec_grouped_gemm_gpu_mask_gen(events, stream, instance, scratch, impl)
                                       : exec_grouped_gemm_cpu_mask_gen(events, stream, instance, scratch, impl, used_prefill_waves);
            if (used_prefill_waves) {
                return ret_env;
            }
            // In OTD mode the grouped_gemm path interleaves OCL kernels with OneDNN
            // grouped matmul on the same in-order queue. The framework's event-based
            // scheduling may proceed to subsequent graph nodes before scatter_reduce
            // completes, causing multi-iteration inference to degrade.
            // Flush the queue only in OTD mode to avoid impacting non-OTD perf.
            on_after_exec_sync(stream);
        } else {
            ret_env = exec_per_expert_onednn_linear(events, stream, instance, scratch);
        }

        if (_has_shared_expert) {
            auto& engine = instance.get_network().get_engine();
            init_shared_primitives(engine, scratch.moe_fusion_wei_addr, static_cast<int>(token_num));
            // Shared expert's down_proj uses sum post-op (output += result), so the
            // scatter_reduce must have written the MoE output first.  Both are on the
            // same in-order OCL queue, so submission order guarantees execution order.
            // No explicit wait() is needed — the in-order queue serializes all GPU work,
            // and any subsequent primitive on the same queue will see the completed output.
            if (is_grouped_gemm(impl) && ret_env) {
                // ensure grouped GEMM fully completes before executing shared expert, which relies on its output being ready;
                // For grouped_gemm path, scatter_reduce (OCL) is preceded by multiple OCL <--> OneDNN
                // transitions inside exec_grouped_gemm_cpu_mask_gen. The implicit ordering between
                // the OCL queue and OneDNN's stream cannot be relied upon across this many
                // back-and-forth submissions, so the shared expert's down_proj sum post-op
                // (which reads+writes final_hidden_states) can race with scatter_reduce.
                // Force the scatter_reduce write to be visible before submitting the shared expert.
                ret_env->wait();
            }
            execute_shared_expert(stream.get_onednn_stream(), static_cast<int>(token_num), hidden_states_mem_ptr, final_hidden_states_mem_ptr, scratch);
        }
        return ret_env;
    }
};

}  // namespace

std::unique_ptr<primitive_impl> moe_3gemm_swiglu_opt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<moe_3gemm_fused_compressed>());
    return std::make_unique<moe_3gemm_swiglu_opt_impl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::moe_3gemm_fused_compressed)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::moe_3gemm_swiglu_opt_impl)

#else

namespace ov::intel_gpu::ocl {

std::unique_ptr<primitive_impl> moe_3gemm_swiglu_opt::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_THROW("moe_3gemm_swiglu_opt depends on onednn.");
}

}  // namespace ov::intel_gpu::ocl

#endif
