// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
#include "moe_3gemm_dyn_quan.hpp"
#include "moe_3gemm_int3_gemm.hpp"
#include "moe_3gemm_int3_gemv.hpp"
#include "moe_otd_runtime.hpp"
#include "moe_3gemm_swiglu_opt.hpp"
#include "moe_scatter_reduction_row_lut.hpp"
#include "openvino/runtime/shared_buffer.hpp"
#include "lru_cache.hpp"
#include "expert_weight_providers.hpp"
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
#    include <limits>
#    include <map>
#    include <mutex>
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

// Where the batched GEMV decode paths (batched_gemv, int3_batched_gemv) compute the shared expert. Fixed at impl creation,
// see select_shared_gemv(); the other paths always run it on OneDNN (execute_shared_expert()).
enum class SharedGemv : uint8_t {
    routed,        // an extra slot per token of the routed experts' kernels, compressed alike (or no shared expert)
    routed_mixed,  // an extra slot per token of the 4-bit routed experts' batched GEMV kernels, which decode its 8-bit weights
                   // too (SHARED_MIXED, see is_shared_mixed_supported())
    batched_gemv,  // its own moe_3gemm_swiglu_mlp.cl dispatches, compiled with make_shared_params()
    int3_gemv,     // its own moe_3gemm_int3.cl dispatches, compiled with make_shared_params()
    onednn,        // OneDNN after the routed experts, when no GEMV kernel takes its compression or shape
};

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
    // int3_tiles: also writes the row tiles of the u3 expert GEMMs (MoE3GemmInt3Gemm).
    explicit MoE3GemmSwigluPrefillMaskGen(bool int3_tiles = false)
        : KernelGenerator("moe_mask_gen", int3_tiles ? "grouped_mask_gen_int3" : "grouped_mask_gen"),
          m_int3_tiles(int3_tiles) {}

protected:
    bool m_int3_tiles;

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = params.typed_desc<moe_3gemm_fused_compressed>()->_gguf_sg_weights ? make_base_jit_constants(params) : KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        for (const auto* name : {"INPUT0_TYPE", "OUTPUT_TYPE", "OPTIONAL_SHAPE_INFO_ARG"}) {
            jit.remove(name);
        }
        jit.make("INPUT0_TYPE", "int");   // topk_id
        jit.make("OUTPUT_TYPE", "int");   // tokens_per_expert
        jit.make("OUTPUT1_TYPE", "int");  // expert end offsets
        jit.make("OUTPUT2_TYPE", "int");  // row_lut
        jit.make("MOE_3GEMM", 1);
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
        auto jit = params.typed_desc<moe_3gemm_fused_compressed>()->_gguf_sg_weights ? make_base_jit_constants(params) : KernelGenerator::get_jit_constants(params);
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
        auto jit = params.typed_desc<moe_3gemm_fused_compressed>()->_gguf_sg_weights ? make_base_jit_constants(params) : KernelGenerator::get_jit_constants(params);
        for (const auto* name : {"INPUT0_TYPE", "INPUT1_TYPE", "INPUT2_TYPE", "OUTPUT_TYPE", "OPTIONAL_SHAPE_INFO_ARG"}) {
            jit.remove(name);
        }
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();

        auto hidden_size = desc->_config.hidden_size;
        const auto dispatch = MoeScatterReductionRowLut::get_dispatch(params.get_device_info().max_work_group_size, hidden_size);

        jit.make("OPTIONAL_SHAPE_INFO_ARG", "");
        jit.make("ACTIVE_EXPERTS", desc->_config.top_k);
        jit.make("HIDDEN_SIZE", hidden_size);
        jit.make("VEC_BLK_SIZE", dispatch.vec_size);
        jit.make("BATCHES_PER_THREAD", dispatch.batches_per_thread);
        jit.make("HIDDEN_SIZE_TAIL", dispatch.has_tail);

        jit.make("INPUT0_TYPE", "half");  // mlp_down output
        jit.make("INPUT1_TYPE", "half");  // experts router weights
        jit.make("INPUT2_TYPE", "int");   // gathered row index per (token, top_k)
        jit.make("OUTPUT_TYPE", "half");
        if (desc->_gguf_sg_weights) {
            jit.make("TO_OUTPUT_TYPE", "convert_half");
        }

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

// The shape constraints of the batched GEMV kernels (moe_3gemm_swiglu_mlp.cl). They come from the kernels, and they also
// keep the dispatch uniform (no non-uniform work-group).
bool is_gemv_shape_supported(const RuntimeParams& params) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t sg = get_gemv_subgroup_size(params);
    const size_t fake_gs = get_gemv_iteration_size(params);
    // A split iteration takes one group per SUBGROUP_SIZE K-elements
    const auto fits = [&](size_t group_size) {
        return group_size < fake_gs ? group_size == sg : group_size % fake_gs == 0;
    };
    // The kernels have block-read branches for ELEMS_PER_LANE 2, 4 and 8 only.
    const bool iteration_ok = fake_gs % sg == 0 && one_of(fake_gs / sg, {size_t{2}, size_t{4}, size_t{8}});
    // An iteration holds whole groups or lies within one, and K is a whole number of iterations. As fake_gs is then a
    // multiple of 32, N is a multiple of N_BLOCK * SUBGROUP_NUM, which keeps the dispatch {.., SG, N / N_BLOCK} /
    // {1, SG, SUBGROUP_NUM} uniform.
    const bool sizes_ok = fits(get_group_size(config, config.hidden_size)) && fits(get_group_size(config, config.inter_size)) &&
                          config.hidden_size % fake_gs == 0 && config.inter_size % fake_gs == 0;
    return iteration_ok && sizes_ok;
}

void check_gemv_shape(const RuntimeParams& params) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    OPENVINO_ASSERT(is_gemv_shape_supported(params),
                    "MoE GEMV kernel does not support hidden_size=",
                    config.hidden_size,
                    ", inter_size=",
                    config.inter_size,
                    ", gate_up_group_size=",
                    get_group_size(config, config.hidden_size),
                    ", down_group_size=",
                    get_group_size(config, config.inter_size),
                    " with SUBGROUP_SIZE=",
                    get_gemv_subgroup_size(params),
                    ": the iteration size ",
                    get_gemv_iteration_size(params),
                    " must be 2, 4 or 8 times SUBGROUP_SIZE, the sizes multiples of it, and smaller groups SUBGROUP_SIZE.");
}

bool is_4bit(ov::element::Type dt) {
    return dt == ov::element::u4 || dt == ov::element::i4;
}

bool is_8bit(ov::element::Type dt) {
    return dt == ov::element::u8 || dt == ov::element::i8;
}

bool routed_weights_are_4bit(const RuntimeParams& params) {
    constexpr std::array routed_weights = {MOE3GemmInputIndex::WEIGHT_0, MOE3GemmInputIndex::WEIGHT_1, MOE3GemmInputIndex::WEIGHT_2};
    return std::all_of(routed_weights.begin(), routed_weights.end(), [&](MOE3GemmInputIndex idx) {
        return is_4bit(params.get_input_layout(static_cast<size_t>(idx)).data_type);
    });
}

// U4_GROUP_LOAD8 of moe_3gemm_swiglu_mlp.cl: unsigned u4 weights on f16 activations, read 8 group-64 iterations at a time
// (one byte per lane), with the weight storage and the per-group arithmetic unchanged
bool can_use_u4_group_load8(const RuntimeParams& params) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const auto is_unsigned = [&](MOE3GemmInputIndex weight) {
        return !ov::element::Type(params.get_input_layout(static_cast<size_t>(weight)).data_type).is_signed();
    };
    const bool sg32 = get_gemv_subgroup_size(params) == 32;
    // Its N_BLOCK 16 gate_up dispatch runs slots * inter_size / 16 subgroups per token, 8 times fewer than the MOE_WIDE one:
    // take it only where one token has a subgroup for every hardware thread, and not where the thread count is unknown. slots
    // is top_k, or 1 for the shared expert on its own.
    const auto& info = params.get_device_info();
    const size_t threads = static_cast<size_t>(info.execution_units_count) * info.num_threads_per_eu;
    const bool fills_gpu = threads != 0 && std::max<size_t>(config.top_k, 1) * config.inter_size / 16 >= threads;
    const bool f16_activations = params.get_input_layout(0).data_type == ov::element::f16;
    // The kernel decodes unsigned nibbles only
    const bool u4_weights = routed_weights_are_4bit(params) && is_unsigned(MOE3GemmInputIndex::WEIGHT_0) && is_unsigned(MOE3GemmInputIndex::WEIGHT_1) &&
                            is_unsigned(MOE3GemmInputIndex::WEIGHT_2);
    // With 32-wide subgroups, groups of 64 make the 64-element iterations (get_gemv_iteration_size()) whole groups
    const bool groups_of_64 = get_group_size(config, config.hidden_size) == 64 && get_group_size(config, config.inter_size) == 64;
    // K a whole number of 8-group loads. N, the K of the other GEMV, is then a multiple of 16 * SUBGROUP_NUM, which keeps
    // the N_BLOCK 16 dispatch {.., SG, N / 16} / {1, SG, SUBGROUP_NUM} uniform.
    const bool whole_loads = config.hidden_size % (8 * 64) == 0 && config.inter_size % (8 * 64) == 0;
    static_assert((8 * 64) % (16 * SUBGROUP_NUM) == 0, "U4_GROUP_LOAD8 needs N a multiple of 16 * SUBGROUP_NUM");
    // Unlike MOE_WIDE, it stages x2[K] (half) and xg_sum[K / FAKE_GROUP_SIZE] (float) in SLM, K = hidden or inter size
    const size_t fake_gs = get_gemv_iteration_size(params);
    const auto slm_bytes = [&](size_t k) {
        return k * sizeof(uint16_t) + k / fake_gs * sizeof(float);
    };
    // Headroom for the kernel's other __local arrays and compiler-owned SLM
    constexpr size_t slm_headroom = 1024;
    const bool fits_slm = std::max(slm_bytes(config.hidden_size), slm_bytes(config.inter_size)) + slm_headroom <= info.max_local_mem_size;
    return sg32 && fills_gpu && f16_activations && u4_weights && groups_of_64 && whole_loads && fits_slm;
}

// MOE_WIDE of moe_3gemm_swiglu_mlp.cl: 4-bit routed experts read 4 bytes of a row per lane (8 K-elements, inside one group)
// in K steps of 8 * SUBGROUP_SIZE. It depends on the routed GEMMs only, so the full and the routed params agree.
bool can_use_moe_wide(const RuntimeParams& params) {
    if (!routed_weights_are_4bit(params)) {
        return false;
    }
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t sg = get_gemv_subgroup_size(params);
    const size_t ks = 8 * sg;
    return sg == 32 && config.hidden_size % ks == 0 && config.inter_size % ks == 0 && get_group_size(config, config.hidden_size) % 8 == 0 &&
           get_group_size(config, config.inter_size) % 8 == 0;
}

// The batched GEMV variant of moe_3gemm_swiglu_mlp.cl: the JIT constants (MOE_WIDE, U4_GROUP_LOAD8 and N_BLOCK) and the
// dispatches of a stage all follow it
enum class GemvScheme {
    slm_staged,      // activations staged in SLM, N_BLOCK rows per subgroup
    wide,            // MOE_WIDE
    u4_group_load8,  // U4_GROUP_LOAD8
};

// U4_GROUP_LOAD8 takes precedence where MOE_WIDE applies too: a subgroup reads the activations once for 16 output rows (MOE_WIDE:
// 2 or 4), and a lane loads the scale and zero point of one of 32 groups once per row pair instead of per row and K step.
GemvScheme get_gemv_scheme(const RuntimeParams& params) {
    if (can_use_u4_group_load8(params)) {
        return GemvScheme::u4_group_load8;
    }
    if (can_use_moe_wide(params)) {
        return GemvScheme::wide;
    }
    return GemvScheme::slm_staged;
}

// Output rows per subgroup of the batched GEMVs. The wide gate_up streams 2 rows of both matrices, which fills the GPU with
// one wave of subgroups for the routed experts; with the shared expert in an extra slot (shared_slot) that would take a
// second wave, so it keeps 4 rows. U4_GROUP_LOAD8 takes 16 rows, a shared slot included, to amortize the activation staging
// over more outputs.
size_t get_gemv_n_block(const RuntimeParams& params, bool down, bool shared_slot) {
    constexpr size_t default_n_block = 4;
    switch (get_gemv_scheme(params)) {
    case GemvScheme::u4_group_load8:
        return 16;
    case GemvScheme::wide:
        return down || shared_slot ? default_n_block : 2;
    case GemvScheme::slm_staged:
        return default_n_block;
    }
    OPENVINO_THROW("Unknown MoE GEMV scheme");
}

// MOE_W_VEC 2 of moe_3gemm_swiglu_mlp.cl (MOE_WIDE): a lane reads 2 dwords of a 4-bit row per K step, which takes K steps of
// 16 * SUBGROUP_SIZE values inside one group
bool use_moe_w_vec2(const RuntimeParams& params, bool down) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t k = down ? config.inter_size : config.hidden_size;
    return get_gemv_scheme(params) == GemvScheme::wide && k % (16 * get_gemv_subgroup_size(params)) == 0 && get_group_size(config, k) % 16 == 0;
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
    const auto gemv_scheme = get_gemv_scheme(params);
    jit.make("N_BLOCK", get_gemv_n_block(params, down, has_shared_expert(params)));
    jit.make("MOE_WIDE", gemv_scheme == GemvScheme::wide ? 1 : 0);
    if (gemv_scheme == GemvScheme::wide) {
        // MOE_W_VEC / MOE_W_UNR: 2 dwords of a 4-bit row per lane and K step where the K size and the groups allow it; gate_up
        // then runs its K loop not unrolled (unrolled 4 times it spilled and ran slower)
        const bool vec2 = use_moe_w_vec2(params, down);
        jit.make("MOE_W_VEC", vec2 ? 2 : 1);
        jit.make("MOE_W_UNR", vec2 && !down ? 1 : 4);
    }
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
    // The compressed weight types: only i4 and i8 are signed
    const bool is_signed_weight = ov::element::Type(own_weight_dt).is_signed();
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
    jit.make("U4_GROUP_LOAD8", gemv_scheme == GemvScheme::u4_group_load8 ? 1 : 0);
    jit.make("GATE_WEIGHT_DT", moe_weight_code(gate_wdt));
    jit.make("UP_WEIGHT_DT", moe_weight_code(up_wdt));
    jit.make("DOWN_WEIGHT_DT", moe_weight_code(down_wdt));

    // Zero points are packed only when they are 4-bit themselves (GGUF Q4_1/Q4_K pair u4 weights with u8 zero points),
    // and signed when their element type is signed (i4/i8).
    const auto zp_int4 = [&](MOE3GemmInputIndex zp_idx) {
        const auto& zp_layout = params.get_input_layout(static_cast<size_t>(zp_idx));
        if (!gemm_has_zp(desc->_config.has_zp, zp_layout)) {
            return false;
        }
        const auto zp_dt = zp_layout.data_type;
        return zp_dt == ov::element::u4 || zp_dt == ov::element::i4;
    };
    const auto zp_signed = [&](MOE3GemmInputIndex zp_idx) {
        const auto& zp_layout = params.get_input_layout(static_cast<size_t>(zp_idx));
        return gemm_has_zp(desc->_config.has_zp, zp_layout) && ov::element::Type(zp_layout.data_type).is_signed();
    };
    jit.make("GATE_ZP_INT4", zp_int4(MOE3GemmInputIndex::ZP_0) ? 1 : 0);
    jit.make("UP_ZP_INT4", zp_int4(MOE3GemmInputIndex::ZP_1) ? 1 : 0);
    jit.make("DOWN_ZP_INT4", zp_int4(MOE3GemmInputIndex::ZP_2) ? 1 : 0);
    jit.make("GATE_ZP_SIGNED", zp_signed(MOE3GemmInputIndex::ZP_0) ? 1 : 0);
    jit.make("UP_ZP_SIGNED", zp_signed(MOE3GemmInputIndex::ZP_1) ? 1 : 0);
    jit.make("DOWN_ZP_SIGNED", zp_signed(MOE3GemmInputIndex::ZP_2) ? 1 : 0);
}

// Whether each GEMM of the shared expert is compressed as that of the routed experts: the same weight, scale and zero point
// types and element counts per expert (so the same group size). The batched GEMV dispatches of the routed experts then
// compute the shared expert too. Otherwise the shared expert has dispatches of its own, compiled with make_shared_params().
bool is_shared_compressed_as_routed(const RuntimeParams& params) {
    const size_t experts = params.typed_desc<moe_3gemm_fused_compressed>()->_config.num_expert;
    for (size_t gemm = 0; gemm < 3; ++gemm) {
        for (size_t i = 0; i < MOE_INPUTS_PER_MATRIX; ++i) {
            const auto& routed = params.get_input_layout(moe_weight_input(gemm) + i);
            const auto& shared = params.get_input_layout(moe_weight_input(gemm, true) + i);
            if (routed.data_type != shared.data_type || routed.count() != experts * shared.count()) {
                return false;
            }
        }
    }
    return true;
}

// The params the GEMV dispatches of the routed experts are compiled with: those of the primitive without the shared expert
// inputs.
RuntimeParams make_routed_params(const RuntimeParams& params) {
    auto routed = params;
    auto desc = std::make_shared<moe_3gemm_fused_compressed>(*params.typed_desc<moe_3gemm_fused_compressed>());
    desc->_config.num_shared_expert = 0;
    routed.desc = std::move(desc);
    routed.input_layouts.resize(static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_WEIGHT));
    return routed;
}

// Group size of the shared expert, one for all its GEMMs (FuseMOECompressedSharedExpert requires it):
// numeric_limits<size_t>::max() if it is compressed per output channel, a single group in each GEMM.
size_t get_shared_group_size(const RuntimeParams& params) {
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    // Scales [1, N, groups, 1]: N is inter_size for gate, hidden_size for down
    const size_t gate_groups = params.get_input_layout(moe_weight_input(0, true) + 1).count() / config.inter_size;
    const size_t down_groups = params.get_input_layout(moe_weight_input(2, true) + 1).count() / config.hidden_size;
    if (gate_groups <= 1 && down_groups <= 1) {
        return std::numeric_limits<size_t>::max();
    }
    return config.hidden_size / std::max<size_t>(gate_groups, 1);
}

// The params the GEMV dispatches of a shared expert compressed otherwise than the routed experts are compiled with: the
// shared expert is the only expert (top_k = 0, so that its slot is the only one), and its weights, scales and zero points
// take the place of the routed ones.
RuntimeParams make_shared_params(const RuntimeParams& params) {
    auto shared = params;
    auto desc = std::make_shared<moe_3gemm_fused_compressed>(*params.typed_desc<moe_3gemm_fused_compressed>());
    auto& config = desc->_config;
    config.num_expert = 1;
    config.top_k = 0;
    config.group_size = get_shared_group_size(params);
    shared.desc = std::move(desc);
    for (size_t i = 0; i < 3 * MOE_INPUTS_PER_MATRIX; ++i) {
        shared.input_layouts[moe_weight_input(0) + i] = params.input_layouts[moe_weight_input(0, true) + i];
    }
    return shared;
}

// Whether the batched GEMV dispatches of 4-bit routed experts can take an 8-bit shared expert as their extra slot
// (SHARED_MIXED of moe_3gemm_swiglu_mlp.cl): the same intermediate size, groups that are whole GEMV iterations of the
// routed experts (which are not split either), and byte zero points if any.
bool is_shared_mixed_supported(const RuntimeParams& params) {
    if (!has_shared_expert(params) || !is_gemv_shape_supported(make_routed_params(params))) {
        return false;
    }
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t sg = get_gemv_subgroup_size(params);
    const size_t fake_gs = get_gemv_iteration_size(params);
    const size_t elems_per_lane = fake_gs / sg;
    if (elems_per_lane != 2 && elems_per_lane != 4) {
        return false;
    }
    if (get_group_size(config, config.hidden_size) < fake_gs || get_group_size(config, config.inter_size) < fake_gs) {
        return false;
    }
    const auto shared_wdt = params.get_input_layout(moe_weight_input(0, true)).data_type;
    for (size_t gemm = 0; gemm < 3; ++gemm) {
        const auto& routed_w = params.get_input_layout(moe_weight_input(gemm));
        const auto& shared_w = params.get_input_layout(moe_weight_input(gemm, true));
        const auto& shared_zp = params.get_input_layout(moe_weight_input(gemm, true) + 2);
        if (!is_4bit(routed_w.data_type) || shared_w.data_type != shared_wdt || !is_8bit(shared_wdt) ||
            shared_w.count() != config.hidden_size * config.inter_size) {
            return false;
        }
        if (gemm_has_zp(config.has_zp, shared_zp) && !is_8bit(shared_zp.data_type)) {
            return false;
        }
    }
    const auto shared_params = make_shared_params(params);
    const auto& shared_config = shared_params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t gate_up_gs = get_group_size(shared_config, config.hidden_size);
    const size_t down_gs = get_group_size(shared_config, config.inter_size);
    return gate_up_gs % fake_gs == 0 && config.hidden_size % gate_up_gs == 0 && down_gs % fake_gs == 0 && config.inter_size % down_gs == 0;
}

// Grid slots per token of the 8-bit shared expert in the routed experts' MOE_WIDE GEMV dispatches (MOE_SHARED_SPLIT of
// moe_3gemm_swiglu_mlp.cl), 1 without SHARED_MIXED. Its u8 rows are twice the bytes of the u4 routed ones: gate_up, one wave of
// work-groups, ran fastest with 4 parts and MOE_SHARED_FIRST, while down, several waves of work-groups, was fastest with one
// part.
size_t get_shared_split(const RuntimeParams& params, bool down) {
    if (!has_shared_expert(params) || is_shared_compressed_as_routed(params) || get_gemv_scheme(params) != GemvScheme::wide) {
        return 1;
    }
    const size_t split = down ? 1 : 4;
    return get_gemv_n_block(params, down, true) % split == 0 ? split : 1;
}

// SHARED_MIXED and the format of the 8-bit shared expert, for the routed experts' GEMV stage that computes it as its extra slot
void add_shared_mixed_consts(const RuntimeParams& params, JitConstants& jit, bool down) {
    if (!has_shared_expert(params) || is_shared_compressed_as_routed(params)) {
        return;
    }
    // The shared expert's work-groups first in dispatch order (MOE_SHARED_FIRST): its longer blocks then start first
    jit.make("MOE_SHARED_SPLIT", get_shared_split(params, down));
    jit.make("MOE_SHARED_FIRST", get_gemv_scheme(params) == GemvScheme::wide ? 1 : 0);
    const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const auto shared_params = make_shared_params(params);
    const auto& shared_config = shared_params.typed_desc<moe_3gemm_fused_compressed>()->_config;
    const size_t gemm = down ? 2 : 0;
    jit.make("SHARED_MIXED", 1);
    jit.make("SHARED_GATE_UP_GROUP_SIZE", get_group_size(shared_config, config.hidden_size));
    jit.make("SHARED_DOWN_GROUP_SIZE", get_group_size(shared_config, config.inter_size));
    // MOE_S_VEC: 2 dwords of an 8-bit shared row per lane and K step in down (gate_up was not faster with it). The kernel takes it
    // with the routed rows' MOE_W_VEC 2 only, whose K steps it follows.
    const size_t shared_down_gs = get_group_size(shared_config, config.inter_size);
    const bool svec2 = down && use_moe_w_vec2(params, true) && (shared_down_gs >= config.inter_size || shared_down_gs % 8 == 0);
    jit.make("MOE_S_VEC", svec2 ? 2 : 1);
    jit.make("SHARED_WEIGHT_IS_SIGNED", params.get_input_layout(moe_weight_input(gemm, true)).data_type == ov::element::i8 ? 1 : 0);
    jit.make("SHARED_HAS_ZP", gemm_has_zp(config.has_zp, params.get_input_layout(moe_weight_input(gemm, true) + 2)) ? 1 : 0);
    const auto shared_zp_signed = [&](size_t matrix) {
        const auto& zp_layout = params.get_input_layout(moe_weight_input(matrix, true) + 2);
        return gemm_has_zp(config.has_zp, zp_layout) && ov::element::Type(zp_layout.data_type).is_signed();
    };
    if (down) {
        jit.make("SHARED_DOWN_ZP_SIGNED", shared_zp_signed(2) ? 1 : 0);
    } else {
        jit.make("SHARED_GATE_ZP_SIGNED", shared_zp_signed(0) ? 1 : 0);
        jit.make("SHARED_UP_ZP_SIGNED", shared_zp_signed(1) ? 1 : 0);
    }
}

class MoE3GemmSwigluMLPGateUp : public KernelGenerator {
public:
    // shared_params: compiled with make_shared_params(), the stage of the shared expert's own dispatch
    explicit MoE3GemmSwigluMLPGateUp(bool shared_params = false) : KernelGenerator("moe_3gemm_swiglu_mlp", shared_params ? "shared_gate_up" : "gate_up") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        add_common_consts(params, jit);
        jit.make("GATE_UP_ENABLE", 1);
        add_gate_activation_jit(jit, desc->_config.activation_type);
        jit.make("SHARED_EXPERT_ENABLE", has_shared_expert(params) ? 1 : 0);
        add_shared_mixed_consts(params, jit, false);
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

class MoE3GemmSwigluMLPDown : public KernelGenerator {
public:
    // shared_params: compiled with make_shared_params(), the stage of the shared expert's own dispatch
    explicit MoE3GemmSwigluMLPDown(bool shared_params = false) : KernelGenerator("moe_3gemm_swiglu_mlp", shared_params ? "shared_down" : "down") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        add_common_consts(params, jit, true);
        jit.make("DOWN_ENABLE", 1);
        jit.make("SHARED_EXPERT_ENABLE", has_shared_expert(params) ? 1 : 0);
        add_shared_mixed_consts(params, jit, true);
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

class MoE3GemmSwigluMLPReduce : public KernelGenerator {
public:
    // shared_input: adds the output of the shared expert's own dispatches (shared_x) to the sum of the routed experts
    explicit MoE3GemmSwigluMLPReduce(bool shared_input = false)
        : KernelGenerator("moe_3gemm_swiglu_mlp", shared_input ? "reduce_shared_input" : "reduce"),
          _shared_input(shared_input) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        add_common_consts(params, jit);
        jit.make("REDUCE_ENABLE", 1);
        jit.make("SHARED_EXPERT_ENABLE", has_shared_expert(params) ? 1 : 0);
        jit.make("SHARED_EXPERT_INPUT", _shared_input ? 1 : 0);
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
    bool _shared_input;
};

// Dispatch parameters of a gate_up + down GEMV stage pair, as compiled with the routed experts' params or make_shared_params()
class GemvDispatch {
public:
    GemvDispatch() = default;

    // From the same functions as the JIT constants of the stages compiled with params
    GemvDispatch(const RuntimeParams& params, bool int3) : _shared_slot(has_shared_expert(params)) {
        const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
        for (const bool down : {false, true}) {
            const size_t gemv = down ? 1 : 0;
            if (int3) {
                const auto proj = down ? MoE3GemmInt3Gemv::Projection::DOWN : MoE3GemmInt3Gemv::Projection::GATE_UP;
                _slots[gemv] = config.top_k + (_shared_slot ? 1 : 0);
                _n_blocks[gemv] = MoE3GemmInt3Gemv::get_nb(params, proj);
            } else {
                _slots[gemv] = config.top_k + (_shared_slot ? get_shared_split(params, down) : 0);
                _n_blocks[gemv] = get_gemv_n_block(params, down, _shared_slot);
            }
        }
        for (size_t matrix = 0; matrix < _has_zp.size(); ++matrix) {
            _has_zp[matrix] = !int3 || get_int3_matrix_desc(params, matrix).has_zp();
        }
    }

    // Whether the shared expert takes slots next to the routed experts
    [[nodiscard]] bool shared_slot() const {
        return _shared_slot;
    }
    // Per GEMV (0 gate_up, 1 down): grid slots per token
    [[nodiscard]] size_t slots(size_t gemv) const {
        return _slots[gemv];
    }
    // Per GEMV (0 gate_up, 1 down): output rows (N_BLOCK) or columns (u3 NB) per subgroup
    [[nodiscard]] size_t n_blocks(size_t gemv) const {
        return _n_blocks[gemv];
    }
    // Per matrix: the batched GEMV always takes a zero point (a placeholder when symmetric), the u3 GEMV with HAS_ZP only
    [[nodiscard]] bool has_zp(size_t matrix) const {
        return _has_zp[matrix];
    }

    void save(BinaryOutputBuffer& ob) const {
        ob << _shared_slot;
        for (size_t gemv = 0; gemv < _slots.size(); ++gemv) {
            ob << _slots[gemv] << _n_blocks[gemv];
        }
        for (const bool zp : _has_zp) {
            ob << zp;
        }
    }

    void load(BinaryInputBuffer& ib) {
        ib >> _shared_slot;
        for (size_t gemv = 0; gemv < _slots.size(); ++gemv) {
            ib >> _slots[gemv] >> _n_blocks[gemv];
        }
        for (bool& zp : _has_zp) {
            ib >> zp;
        }
    }

private:
    bool _shared_slot = false;
    std::array<size_t, 2> _slots{};
    std::array<size_t, 2> _n_blocks{};
    std::array<bool, 3> _has_zp{};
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

static int moe_gguf_decode_code(const ov::element::Type& type) {
    if (type == ov::element::ggufq4k)
        return 1;
    if (type == ov::element::ggufq5k)
        return 2;
    if (type == ov::element::ggufq6k)
        return 3;
    return 0;
}

static int moe_gguf_sg_choose_ksplit(size_t base_groups, size_t split_space, size_t target = 2048, size_t maxk = 8) {
    if (const char* env = std::getenv("OV_GPU_MOE_GGUF_SG_KSPLIT")) {
        int value = static_cast<int>(std::atol(env));
        if (value > 0) {
            OPENVINO_ASSERT((value & (value - 1)) == 0 && static_cast<size_t>(value) <= std::min(split_space, maxk),
                            "[GPU] Invalid MoE GGUF SG KSPLIT");
            return value;
        }
    }
    if (base_groups >= 512)
        return 1;
    size_t split = std::max<size_t>(1, (target + base_groups / 2) / std::max<size_t>(base_groups, 1));
    split = std::min({split, split_space, maxk});
    size_t power = 1;
    while (power * 2 <= split)
        power *= 2;
    return static_cast<int>(power);
}

class MoE3GemmSwigluGgufSGGateUp : public KernelGenerator {
public:
    MoE3GemmSwigluGgufSGGateUp() : KernelGenerator("moe_gguf_sg_gemv", "gate_up_sg") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        const auto weight_dt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0)).data_type;
        const int hidden_size = static_cast<int>(desc->_config.hidden_size);
        const int inter_size = static_cast<int>(desc->_config.inter_size);
        const int experts_per_token = static_cast<int>(desc->_config.top_k);
        const size_t base_groups = (static_cast<size_t>(inter_size) / 16) * static_cast<size_t>(experts_per_token);
        const size_t split_space = static_cast<size_t>(hidden_size) / 256;
        const int ksplit = moe_gguf_sg_choose_ksplit(base_groups, split_space);
        jit.add({
            make_jit_constant("GATE_UP_SG_ENABLE", 1),
            make_jit_constant("GATEUP_DECODE", moe_gguf_decode_code(weight_dt)),
            make_jit_constant("EXPERTS_PER_TOKEN", experts_per_token),
            make_jit_constant("HIDDEN_SIZE", hidden_size),
            make_jit_constant("INTERMEDIATE_SIZE", inter_size),
            make_jit_constant("KSPLIT", ksplit),
        });
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams&, KernelData&, ImplRuntimeParams*) {}};
    }
};

class MoE3GemmSwigluGgufSGDownMerge : public KernelGenerator {
public:
    MoE3GemmSwigluGgufSGDownMerge() : KernelGenerator("moe_gguf_sg_gemv", "down_merge_sg") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        const auto weight_dt = params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_2)).data_type;
        const int hidden_size = static_cast<int>(desc->_config.hidden_size);
        const int inter_size = static_cast<int>(desc->_config.inter_size);
        const int experts_per_token = static_cast<int>(desc->_config.top_k);
        const size_t base_groups = static_cast<size_t>(hidden_size) / 16;
        const size_t split_space = static_cast<size_t>(experts_per_token) * (static_cast<size_t>(inter_size) / 256);
        const int ksplit = moe_gguf_sg_choose_ksplit(base_groups, split_space);
        jit.add({
            make_jit_constant("DOWN_MERGE_SG_ENABLE", 1),
            make_jit_constant("DOWN_DECODE", moe_gguf_decode_code(weight_dt)),
            make_jit_constant("EXPERTS_PER_TOKEN", experts_per_token),
            make_jit_constant("HIDDEN_SIZE", hidden_size),
            make_jit_constant("INTERMEDIATE_SIZE", inter_size),
            make_jit_constant("KSPLIT", ksplit),
        });
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams&, KernelData&, ImplRuntimeParams*) {}};
    }
};

static int moe_gguf_shared_scalar_lws(int hidden_size) {
    size_t lws = 256;
    while (lws > 1 && lws > static_cast<size_t>(hidden_size))
        lws /= 2;
    return static_cast<int>(lws);
}

class MoE3GemmSwigluSharedGateScalarQ8_0 : public KernelGenerator {
public:
    MoE3GemmSwigluSharedGateScalarQ8_0() : KernelGenerator("moe_gguf_sg_gemv", "shared_gate_scalar_q8_0") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        const int hidden_size = static_cast<int>(desc->_config.hidden_size);
        jit.add({make_jit_constant("SHARED_GATE_SCALAR_Q8_0_ENABLE", 1),
                 make_jit_constant("HIDDEN_SIZE", hidden_size),
                 make_jit_constant("SHARED_SCALAR_LWS", moe_gguf_shared_scalar_lws(hidden_size))});
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams&, KernelData&, ImplRuntimeParams*) {}};
    }
};

class MoE3GemmSwigluSharedGateUpQ8_0 : public KernelGenerator {
public:
    MoE3GemmSwigluSharedGateUpQ8_0() : KernelGenerator("moe_gguf_sg_gemv", "shared_gate_up_q8_0") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        const int hidden_size = static_cast<int>(desc->_config.hidden_size);
        const int inter_size = static_cast<int>(desc->_config.inter_size);
        const int ksplit = moe_gguf_sg_choose_ksplit(static_cast<size_t>(inter_size) / 16, static_cast<size_t>(hidden_size) / 32);
        jit.add({make_jit_constant("SHARED_GATE_UP_Q8_0_ENABLE", 1),
                 make_jit_constant("HIDDEN_SIZE", hidden_size),
                 make_jit_constant("INTERMEDIATE_SIZE", inter_size),
                 make_jit_constant("KSPLIT", ksplit)});
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams&, KernelData&, ImplRuntimeParams*) {}};
    }
};

class MoE3GemmSwigluSharedDownMergeQ8_0 : public KernelGenerator {
public:
    MoE3GemmSwigluSharedDownMergeQ8_0() : KernelGenerator("moe_gguf_sg_gemv", "shared_down_merge_q8_0") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        const int hidden_size = static_cast<int>(desc->_config.hidden_size);
        const int inter_size = static_cast<int>(desc->_config.inter_size);
        const int ksplit = moe_gguf_sg_choose_ksplit(static_cast<size_t>(hidden_size) / 16, static_cast<size_t>(inter_size) / 32);
        jit.add({make_jit_constant("SHARED_DOWN_MERGE_Q8_0_ENABLE", 1),
                 make_jit_constant("HIDDEN_SIZE", hidden_size),
                 make_jit_constant("INTERMEDIATE_SIZE", inter_size),
                 make_jit_constant("KSPLIT", ksplit)});
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams&, KernelData&, ImplRuntimeParams*) {}};
    }
};

constexpr int gguf_moe_requant_group = 32;
constexpr int gguf_moe_transcode_subgroup = 16;
constexpr std::array gguf_moe_projections{MOE3GemmInputIndex::WEIGHT_0,
                                         MOE3GemmInputIndex::WEIGHT_1,
                                         MOE3GemmInputIndex::WEIGHT_2,
                                         MOE3GemmInputIndex::SHARED_GATE_WEIGHT,
                                         MOE3GemmInputIndex::SHARED_UP_WEIGHT,
                                         MOE3GemmInputIndex::SHARED_DOWN_WEIGHT};

bool gguf_moe_prefill_transcode_enabled() {
    static const bool enabled = [] {
        const auto* env = std::getenv("OV_GPU_GGUF_MOE_PREFILL_TRANSCODE");
        return env == nullptr || std::atol(env) != 0;
    }();
    return enabled;
}

size_t gguf_moe_default_batched_gemv_threshold() {
    static const size_t threshold = []() -> size_t {
        const auto* env = std::getenv("OV_GPU_GGUF_MOE_BATCHED_GEMV_THRESHOLD");
        if (env == nullptr || *env < '1' || *env > '9') {
            return 32;
        }
        char* end = nullptr;
        const auto value = std::strtoul(env, &end, 10);
        return *end == '\0' && value <= 1024 ? value : 32;
    }();
    return threshold;
}

struct GgufMoeTranscodeArena {
    struct Buffers {
        std::array<memory::ptr, gguf_moe_projections.size()> weights;
        std::array<memory::ptr, gguf_moe_projections.size()> scales;
    };
    std::mutex mutex;
    std::map<const cldnn::stream*, Buffers> streams;
};

std::shared_ptr<GgufMoeTranscodeArena> get_gguf_moe_transcode_arena(const cldnn::engine& engine) {
    static std::mutex mutex;
    static std::map<const cldnn::engine*, std::weak_ptr<GgufMoeTranscodeArena>> registry;
    std::lock_guard lock(mutex);
    auto& entry = registry[&engine];
    if (auto arena = entry.lock()) {
        return arena;
    }
    auto arena = std::make_shared<GgufMoeTranscodeArena>();
    entry = arena;
    return arena;
}

class MoE3GemmSwigluGgufTranscode : public KernelGenerator {
public:
    MoE3GemmSwigluGgufTranscode(MOE3GemmInputIndex weight, bool shared, bool down)
        : KernelGenerator("moe_gguf_transcode"), weight(weight), shared(shared), down(down) {}

protected:
    [[nodiscard]] std::string get_entry_point(const RuntimeParams& params) const override {
        const auto& config = params.typed_desc<moe_3gemm_fused_compressed>()->_config;
        const auto type = params.get_input_layout(static_cast<size_t>(weight)).data_type;
        return get_kernel_name() + "_" + ov::element::Type(type).get_type_name() + "_E" + std::to_string(shared ? 1 : config.num_expert) +
               "_N" + std::to_string(down ? config.hidden_size : config.inter_size) + "_K" +
               std::to_string(down ? config.inter_size : config.hidden_size);
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = desc->_config;
        const auto type = params.get_input_layout(static_cast<size_t>(weight)).data_type;
        const char* type_flag = nullptr;
        if (type == ov::element::ggufq4k)
            type_flag = "GGUF_IS_Q4_K";
        else if (type == ov::element::ggufq5k)
            type_flag = "GGUF_IS_Q5_K";
        else if (type == ov::element::ggufq6k)
            type_flag = "GGUF_IS_Q6_K";
        else if (type == ov::element::ggufq80)
            type_flag = "GGUF_IS_Q8_0";
        OPENVINO_ASSERT(desc->_gguf_sg_weights && type_flag, "Unsupported GGUF MoE transcode layout or type: ", type);
        const bool to_i4 = type == ov::element::ggufq4k;
        jit.add({
            make_jit_constant("NUM_EXPERTS", shared ? 1 : static_cast<int>(config.num_expert)),
            make_jit_constant("N_SIZE", static_cast<int>(down ? config.hidden_size : config.inter_size)),
            make_jit_constant("K_SIZE", static_cast<int>(down ? config.inter_size : config.hidden_size)),
            make_jit_constant("GGUF_BLOCK_ELEM", static_cast<int>(ov::element::gguf_block_elem_count(type))),
            make_jit_constant("GGUF_BLOCK_BYTES", static_cast<int>(ov::element::gguf_block_byte_size(type))),
            make_jit_constant("REQUANT_GROUP", gguf_moe_requant_group),
            make_jit_constant("TRANSCODE_TO_I4", to_i4 ? 1 : 0),
            make_jit_constant("QMAX", to_i4 ? 7 : 127),
            make_jit_constant("SG_SIZE", gguf_moe_transcode_subgroup),
            make_jit_constant("GGUF_SG_LAYOUT", 1),
            make_jit_constant(type_flag, 1),
        });
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        return {};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams&, KernelData&, ImplRuntimeParams*) {}};
    }

private:
    MOE3GemmInputIndex weight;
    bool shared;
    bool down;
};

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
    Stage::Ptr mlp_reduce = make_stage<MoE3GemmSwigluMLPReduce>();
    Stage::Ptr gguf_sg_gate_up = make_stage<MoE3GemmSwigluGgufSGGateUp>();
    Stage::Ptr gguf_sg_down_merge = make_stage<MoE3GemmSwigluGgufSGDownMerge>();
    Stage::Ptr gguf_sg_shared_gate_scalar = make_stage<MoE3GemmSwigluSharedGateScalarQ8_0>();
    Stage::Ptr gguf_sg_shared_gate_up = make_stage<MoE3GemmSwigluSharedGateUpQ8_0>();
    Stage::Ptr gguf_sg_shared_down_merge = make_stage<MoE3GemmSwigluSharedDownMergeQ8_0>();
    // A shared expert compressed otherwise than the routed experts (SharedGemv::batched_gemv / int3_gemv) has GEMV
    // dispatches of its own, and the reduction of the routed experts adds their output
    Stage::Ptr mlp_gate_up_shared = make_stage<MoE3GemmSwigluMLPGateUp>(/*shared_params=*/true);
    Stage::Ptr mlp_down_shared = make_stage<MoE3GemmSwigluMLPDown>(/*shared_params=*/true);
    Stage::Ptr mlp_reduce_shared_input = make_stage<MoE3GemmSwigluMLPReduce>(/*shared_input=*/true);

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
    Stage::Ptr int3_gemv_gate_up_shared = make_stage<MoE3GemmInt3Gemv>(MoE3GemmInt3Gemv::Projection::GATE_UP, /*shared_params=*/true);
    Stage::Ptr int3_gemv_down_shared = make_stage<MoE3GemmInt3Gemv>(MoE3GemmInt3Gemv::Projection::DOWN, /*shared_params=*/true);
    // Dynamic quantization of the grouped GEMM path activations, and the u3 expert GEMMs on them
    Stage::Ptr dyn_quan_quantize_gate_up = make_stage<MoE3GemmDynQuanQuantize>(MoE3GemmDynQuan::Projection::GATE_UP);
    Stage::Ptr dyn_quan_quantize_down = make_stage<MoE3GemmDynQuanQuantize>(MoE3GemmDynQuan::Projection::DOWN);
    Stage::Ptr dyn_quan_gather_hidden_states = make_stage<MoE3GemmSwigluPrefillGather>(MoeGatherRows::dq_hidden_states);
    Stage::Ptr dyn_quan_gather_hidden_states_scales = make_stage<MoE3GemmSwigluPrefillGather>(MoeGatherRows::dq_hidden_states_scales);
    Stage::Ptr int3_up = make_stage<MoE3GemmInt3Gemm>(MoE3GemmInt3Gemm::Projection::GATE_UP);
    Stage::Ptr int3_gate = make_stage<MoE3GemmInt3Gemm>(MoE3GemmInt3Gemm::Projection::GATE_UP, /*gate=*/true);
    Stage::Ptr int3_down = make_stage<MoE3GemmInt3Gemm>(MoE3GemmInt3Gemm::Projection::DOWN);
    std::array<Stage::Ptr, gguf_moe_projections.size()> gguf_transcode_stages = [&] {
        std::array<Stage::Ptr, gguf_moe_projections.size()> stages;
        for (size_t idx = 0; idx < stages.size(); ++idx) {
            stages[idx] = make_stage<MoE3GemmSwigluGgufTranscode>(gguf_moe_projections[idx], idx >= 3, idx % 3 == 2);
        }
        return stages;
    }();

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
    // Group sizes of the shared expert's GEMMs
    int _shared_gate_up_group_size = 0;
    int _shared_down_group_size = 0;
    bool _gguf_sg_weights = false;
    std::shared_ptr<GgufMoeTranscodeArena> _gguf_transcode_arena;
    std::shared_ptr<IExpertWeightProvider> _weight_provider;
    // OTD slot ids read by kernels that are still in flight when execute() returns,
    // so the buffer must outlive the per-call scratch_buffers.
    memory::ptr _expert_index_buffer;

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
            instance._weights.gate_w = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0));
            instance._weights.gate_z = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::ZP_0));
            instance._weights.gate_s = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SCALE_0));

            instance._weights.up_w = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_1));
            instance._weights.up_z = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::ZP_1));
            instance._weights.up_s = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SCALE_1));

            instance._weights.down_w = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_2));
            instance._weights.down_z = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::ZP_2));
            instance._weights.down_s = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::SCALE_2));
            _weight_provider->bind(instance._weights);
        }
    }

    void prepare_weight_pointers(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, scratch_buffers& scratch) {
        if (_weight_provider->is_offloaded()) {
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
        auto& dnnl_weights = _dnnl_weights[expert_no];
        auto lru_expert_no = static_cast<int64_t>(
            _weight_provider->acquire_one(static_cast<uint32_t>(expert_no), get_routed_inputs(instance), get_slot_views(instance), stream));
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
        return true;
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

    // has_shared_expert() of the primitive's params, which the JIT constants of the GEMV stages use too
    bool _has_shared_expert = false;
    struct SharedExpertCached {
        onednn_linear gate_proj;
        onednn_linear up_proj;
        onednn_linear down_proj;
        onednn_linear gate_gate_proj;
        std::array<const void*, 6> transcode_handles{};
        std::array<const void*, 5> mem_key{};
        dnnl::memory input_dnnl;
        dnnl::memory output_dnnl;
        dnnl::memory up_dnnl;
        dnnl::memory gate_dnnl;
        dnnl::memory scalar_gate_dnnl;
    };
    LruCache<int, std::shared_ptr<SharedExpertCached>> _shared_kernels{32};

    static constexpr size_t kGroupedGpuMaskGenMaxTokens = 16;

    // Instance-specific flags (not static to avoid race conditions)
    // Set by config: build the routing masks on the GPU for prefill, overriding the per-impl heuristic
    bool force_gpu_mask_gen_prefill = false;
    // Max token_num for which GPU mask gen is used by default (0 when OTD or num_expert > max_work_group_size,
    // kGroupedGpuMaskGenMaxTokens for OneDNN grouped_gemm on Xe2+ XMX, 1 otherwise).
    size_t gpu_mask_gen_max_tokens = 0;
    // Weights without a batched GEMV OCL kernel run decode through OneDNN grouped GEMM instead
    MoeGemmImpl decode_impl = MoeGemmImpl::batched_gemv;  // token_num <= batched_gemv_threshold
    MoeGemmImpl prefill_impl = MoeGemmImpl::per_expert_onednn;
    size_t batched_gemv_threshold = 32;
    // Where the GEMV decode paths compute the shared expert
    SharedGemv shared_gemv = SharedGemv::routed;
    [[nodiscard]] bool shared_in_routed_slot() const {
        return shared_gemv == SharedGemv::routed || shared_gemv == SharedGemv::routed_mixed;
    }
    // Whether the shared expert has GEMV dispatches of its own (shared_dispatch)
    [[nodiscard]] bool shared_has_own_gemv() const {
        return shared_gemv == SharedGemv::batched_gemv || shared_gemv == SharedGemv::int3_gemv;
    }
    // Whether the routed experts' GEMV dispatches, or the shared expert's own ones (shared_own), run the u3 kernels
    [[nodiscard]] bool gemv_int3(bool shared_own) const {
        return shared_own ? shared_gemv == SharedGemv::int3_gemv : decode_impl == MoeGemmImpl::int3_batched_gemv;
    }
    // The gate_up or down GEMV stage of the routed experts' dispatches, or of the shared expert's own ones (shared_own).
    // The single place that maps them to a stage, so that a dispatch runs the stage compiled with its params.
    template <typename Self>
    static auto& gemv_stage(Self& self, bool shared_own, bool down) {
        if (self.gemv_int3(shared_own)) {
            if (shared_own) {
                return down ? self.int3_gemv_down_shared : self.int3_gemv_gate_up_shared;
            }
            return down ? self.int3_gemv_down : self.int3_gemv_gate_up;
        }
        if (shared_own) {
            return down ? self.mlp_down_shared : self.mlp_gate_up_shared;
        }
        return down ? self.mlp_down : self.mlp_gate_up;
    }
    // Whether the OneDNN grouped matmuls may run on dynamically quantized activations (is_onednn_dyn_quan_supported()),
    // which they do above dyn_quan_threshold tokens
    bool onednn_dyn_quan = false;
    // Token count (<=) up to which the grouped GEMM path stays on f16 activations: int3_grouped_gemm falls back to the
    // OneDNN grouped_gemm there, and the OneDNN grouped matmuls don't quantize
    size_t dyn_quan_threshold = 0;
    // shared_dispatch is set for SharedGemv::batched_gemv / int3_gemv only
    GemvDispatch routed_dispatch;
    GemvDispatch shared_dispatch;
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
        if (_gguf_sg_weights && !gguf_moe_prefill_transcode_enabled()) {
            return MoeGemmImpl::batched_gemv;
        }
        const auto impl = token_num <= batched_gemv_threshold ? decode_impl : prefill_impl;
        if (impl == MoeGemmImpl::int3_grouped_gemm && token_num <= dyn_quan_threshold) {
            return MoeGemmImpl::grouped_gemm;
        }
        return impl;
    }

    // Whether the routing masks are built on the GPU (no host wait on topk) or on the host.
    // Up to gpu_mask_gen_max_tokens (16 on Xe2+ XMX OneDNN grouped_gemm, 1 on u3 int3_grouped_gemm / older arches),
    // passing token_num as DNNL_ARG_HINT_MAX_GROUP_SIZE avoids per-layer host sync; larger prefills compute the exact max on CPU.
    bool should_use_gpu_mask_gen(MoeGemmImpl impl, size_t token_num) const {
        if (gpu_mask_gen_max_tokens == 0 || !is_grouped_gemm(impl)) {
            return false;
        }
        return force_gpu_mask_gen_prefill || token_num <= gpu_mask_gen_max_tokens;
    }

    // Whether the grouped GEMM GPU mask gen stage and its per-expert buffers are needed
    bool needs_grouped_gpu_mask_gen() const {
        if (gpu_mask_gen_max_tokens == 0) {
            return false;
        }
        return is_grouped_gemm(decode_impl) ||
               (is_grouped_gemm(prefill_impl) && (force_gpu_mask_gen_prefill || batched_gemv_threshold < gpu_mask_gen_max_tokens));
    }

    size_t compute_gpu_mask_gen_max_tokens(const cldnn::device_info& dev_info, size_t num_expert) const {
        if (_weight_provider->is_offloaded() || num_expert > dev_info.max_work_group_size) {
            return 0;
        }
        return (!uses_int3_gemm() && dev_info.arch >= gpu_arch::xe2) ? kGroupedGpuMaskGenMaxTokens : 1;
    }

    // Resident single-token decode on the batched GEMV path uses none of the gather/scatter scratch buffers
    bool needs_gather_scratch(size_t token_num) const {
        return token_num > 1 || is_grouped_gemm(decode_impl) || (token_num == 1 && _weight_provider->is_offloaded());
    }

    // Whether a call binds scratch.x and scratch.gate: the gather paths use them, and so do the shared expert's own GEMV
    // dispatches and the OneDNN shared expert. The batched GEMV paths with the shared expert in the routed slots, or
    // without one, leave them unused.
    bool needs_gate_up_scratch(size_t token_num) const {
        return needs_gather_scratch(token_num) || !shared_in_routed_slot();
    }

    // The batched GEMV kernels decode every weight type the primitive takes but u3, which has kernels of its own
    static bool is_batched_gemv_supported(data_types weight_dt) {
        return weight_dt != data_types::u3 && one_of(ov::element::Type(weight_dt), get_moe_compressed_weight_types());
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

    // Weights without a batched GEMV OCL kernel decode through the grouped GEMM path instead. The routed experts decide: a
    // shared expert the u3 GEMV can't take next to them gets kernels of its own (select_shared_gemv()).
    static MoeGemmImpl select_decode_impl(const RuntimeParams& params, data_types weight_dt) {
        if (MoE3GemmInt3Gemv::is_supported(has_shared_expert(params) ? make_routed_params(params) : params)) {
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
        init_shared_expert(params);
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
        gpu_mask_gen_max_tokens = compute_gpu_mask_gen_max_tokens(params.get_device_info(), static_cast<size_t>(cur_moe->_config.num_expert));

        batched_gemv_threshold = config.get_moe_batched_gemv_threshold();
        if (batched_gemv_threshold == 0) {
            if (cur_moe->_gguf_sg_weights) {
                batched_gemv_threshold = gguf_moe_default_batched_gemv_threshold();
            } else if (decode_impl == MoeGemmImpl::int3_batched_gemv) {
                // The u3 GEMV loses to the grouped GEMM much earlier than the other GEMVs
                batched_gemv_threshold = MoE3GemmInt3Gemv::get_default_threshold(params);
            } else if (prefill_impl == MoeGemmImpl::grouped_gemm && gpu_mask_gen_max_tokens == kGroupedGpuMaskGenMaxTokens && routed_weights_are_4bit(params)) {
                // For 4-bit routed weights from 6 tokens onward, XMX grouped GEMM with GPU mask gen outperforms per-(token, expert)
                // SIMT batched GEMV across discrete and integrated Xe2/Xe3 GPUs while keeping 1..5-token steps on GEMV.
                // 8-bit weights stay on the 32-token default because OneDNN grouped GEMM falls back to heuristic strategies there.
                batched_gemv_threshold = 5;
            } else {
                batched_gemv_threshold = 32;
            }
        }
        GPU_DEBUG_TRACE_DETAIL << "[DEBUG] moe_3gemm_swiglu_opt_impl(): batched_gemv_threshold=" << batched_gemv_threshold << std::endl;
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

        if (cur_moe->_gguf_sg_weights) {
            decode_impl = MoeGemmImpl::batched_gemv;
            prefill_impl = config.get_use_onednn() ? MoeGemmImpl::grouped_gemm : MoeGemmImpl::batched_gemv;
            onednn_dyn_quan = false;
            _shared_gate_up_group_size = _shared_down_group_size = gguf_moe_requant_group;
            std::vector<Stage*> stages{gguf_sg_gate_up.get(), gguf_sg_down_merge.get()};
            if (cur_moe->_config.num_shared_expert == 1) {
                stages.insert(stages.end(), {gguf_sg_shared_gate_scalar.get(), gguf_sg_shared_gate_up.get(), gguf_sg_shared_down_merge.get()});
            }
            if (is_grouped_gemm(prefill_impl)) {
                stages.insert(stages.end(), {grouped_gemm_prefill_gather.get(), grouped_gemm_prefill_gather_aligned.get(), prefill_scatter_reduce_row_lut.get()});
                if (needs_grouped_gpu_mask_gen()) {
                    stages.push_back(grouped_gemm_mask_gen.get());
                }
                const size_t count = cur_moe->_config.num_shared_expert == 1 ? gguf_transcode_stages.size() : 3;
                for (size_t idx = 0; idx < count; ++idx) {
                    stages.push_back(gguf_transcode_stages[idx].get());
                }
            }
            for (auto* stage : stages) {
                stage->kd = stage->codegen->get_kernel_data(params);
                const auto position = std::find(_stages.begin(), _stages.end(), stage);
                OPENVINO_ASSERT(position != _stages.end(), "[GPU] MoE SG stage is not registered");
                _order.push_back(static_cast<size_t>(std::distance(_stages.begin(), position)));
            }
            return;
        }

        // Don't change the order of stages
        add_stage(gather, params);
        add_stage(scatter, params);
        // The batched GEMV kernels have no code path for this weight type, so they are not built
        if (decode_impl == MoeGemmImpl::batched_gemv || decode_impl == MoeGemmImpl::int3_batched_gemv) {
            // A shared expert out of the routed experts' kernels leaves them with their own params
            const auto routed_params = shared_in_routed_slot() ? params : make_routed_params(params);
            if (!gemv_int3(false)) {
                // Checked here: add_stage() swallows exceptions from kernel generation and drops the stage.
                check_gemv_shape(routed_params);
            }
            add_stage(gemv_stage(*this, false, false), routed_params);
            add_stage(gemv_stage(*this, false, true), routed_params);
            routed_dispatch = GemvDispatch(routed_params, gemv_int3(false));
            add_stage(shared_has_own_gemv() ? mlp_reduce_shared_input : mlp_reduce, routed_params);
            if (shared_has_own_gemv()) {
                const auto shared_params = make_shared_params(params);
                add_stage(gemv_stage(*this, true, false), shared_params);
                add_stage(gemv_stage(*this, true, true), shared_params);
                shared_dispatch = GemvDispatch(shared_params, gemv_int3(true));
            }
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
    }

    // Where the GEMV decode path (decode_impl) computes the shared expert. The routed experts' kernels take it as one more slot
    // per token if it is compressed alike: the same compression per GEMM for the batched GEMV, the same u3 layout for the u3
    // one. Otherwise each expert kind decodes on its own GEMV, or the shared expert on OneDNN if no GEMV takes it.
    static SharedGemv select_shared_gemv(const RuntimeParams& params, MoeGemmImpl decode_impl) {
        const bool gemv_decode = decode_impl == MoeGemmImpl::batched_gemv || decode_impl == MoeGemmImpl::int3_batched_gemv;
        // Not a GEMV decode: OneDNN, as for prefill
        if (!has_shared_expert(params) || !gemv_decode) {
            return SharedGemv::routed;
        }
        if (decode_impl == MoeGemmImpl::batched_gemv ? is_shared_compressed_as_routed(params) : MoE3GemmInt3Gemv::is_supported(params)) {
            return SharedGemv::routed;
        }
        if (decode_impl == MoeGemmImpl::batched_gemv && is_shared_mixed_supported(params)) {
            return SharedGemv::routed_mixed;
        }
        const auto shared_params = make_shared_params(params);
        const auto weight_dt = shared_params.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::WEIGHT_0)).data_type;
        if (MoE3GemmInt3Gemv::is_supported(shared_params)) {
            return SharedGemv::int3_gemv;
        }
        if (is_batched_gemv_supported(weight_dt) && is_gemv_shape_supported(shared_params)) {
            return SharedGemv::batched_gemv;
        }
        return SharedGemv::onednn;
    }

    // Whether there is a shared expert, its group sizes, and where the GEMV decode path computes it
    void init_shared_expert(const RuntimeParams& params) {
        _has_shared_expert = has_shared_expert(params);
        if (!_has_shared_expert) {
            return;
        }
        const auto shared_params = make_shared_params(params);
        const auto& shared_config = shared_params.typed_desc<moe_3gemm_fused_compressed>()->_config;
        _shared_gate_up_group_size = static_cast<int>(get_group_size(shared_config, shared_config.hidden_size));
        _shared_down_group_size = static_cast<int>(get_group_size(shared_config, shared_config.inter_size));
        shared_gemv = select_shared_gemv(params, decode_impl);
    }

    void init(const std::shared_ptr<const moe_3gemm_fused_compressed>& cur_moe) {
        _gguf_sg_weights = cur_moe->_gguf_sg_weights;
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
                        if (gemm_has_zp(cur_moe->_config.has_zp, moe_fusion_wei_addr.zp[i])) {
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

    SharedExpertCached& get_shared_primitives(cldnn::engine& engine, const struct moe_fusion_weights_base_addr& addr, int batch, bool config_has_zp) {
        std::array<const void*, 6> handles{};
        if (_gguf_sg_weights) {
            for (size_t idx = 0; idx < 3; ++idx) {
                handles[idx] = addr.shared_weight[idx]->buffer_ptr();
                handles[idx + 3] = addr.shared_scale[idx]->buffer_ptr();
            }
        }
        if (auto cached = _shared_kernels.get(batch); cached && cached->transcode_handles == handles) {
            return *cached;
        }

        OPENVINO_ASSERT(addr.shared_weight[0], "MoE shared expert enabled (num_shared_expert > 0) but shared weight buffers are not bound");
        // Set by init_shared_expert() for a primitive with all the shared expert inputs
        OPENVINO_ASSERT(_shared_gate_up_group_size > 0 && _shared_down_group_size > 0,
                        "MoE shared expert group sizes are not initialized: the primitive lacks shared expert inputs");

        _shared_intermediate_size = static_cast<int>(addr.shared_weight[0]->get_layout().count() / _hidden_size);
        auto eng = engine.get_onednn_engine();
        using t = onednn_matmul::type;

        // A symmetric GEMM has a dynamic placeholder instead of the zero point
        const auto is_valid_zp = [&](const memory::ptr& m) {
            return gemm_has_zp(config_has_zp, m);
        };

        auto entry = std::make_shared<SharedExpertCached>();
        entry->transcode_handles = handles;

        // 1. Up (Standard Linear)
        auto up_w_dt = convert_data_type(addr.shared_weight[1]->get_layout().data_type);
        auto up_w = convert2dnnl(addr.shared_weight[1], {_hidden_size, _shared_intermediate_size}, dnnl::memory::format_tag::ba);
        auto up_s =
            addr.shared_scale[1]
                ? convert2dnnl(addr.shared_scale[1], {_hidden_size / _shared_gate_up_group_size, _shared_intermediate_size}, dnnl::memory::format_tag::ab)
                : dnnl::memory();
        auto up_z = is_valid_zp(addr.shared_zp[1]) ? convert_zp2dnnl(addr.shared_zp[1], _hidden_size / _shared_gate_up_group_size, _shared_intermediate_size, 0)
                                                   : dnnl::memory();
        entry->up_proj = onednn_linear::create(eng,
                                               dnnl::memory::data_type::f16,
                                               up_w_dt,
                                               batch,
                                               _hidden_size,
                                               _shared_intermediate_size,
                                               _shared_gate_up_group_size,
                                               t::none,
                                               up_w,
                                               up_s,
                                               up_z);

        // 2. Gate (SiLU + BinMul)
        auto gate_w_dt = convert_data_type(addr.shared_weight[0]->get_layout().data_type);
        auto gate_w = convert2dnnl(addr.shared_weight[0], {_hidden_size, _shared_intermediate_size}, dnnl::memory::format_tag::ba);
        auto gate_s =
            addr.shared_scale[0]
                ? convert2dnnl(addr.shared_scale[0], {_hidden_size / _shared_gate_up_group_size, _shared_intermediate_size}, dnnl::memory::format_tag::ab)
                : dnnl::memory();
        auto gate_z = is_valid_zp(addr.shared_zp[0])
                          ? convert_zp2dnnl(addr.shared_zp[0], _hidden_size / _shared_gate_up_group_size, _shared_intermediate_size, 0)
                          : dnnl::memory();
        entry->gate_proj = onednn_linear::create(eng,
                                                 dnnl::memory::data_type::f16,
                                                 gate_w_dt,
                                                 batch,
                                                 _hidden_size,
                                                 _shared_intermediate_size,
                                                 _shared_gate_up_group_size,
                                                 t::with_gate_act_bin_mul,
                                                 gate_w,
                                                 gate_s,
                                                 gate_z,
                                                 moe_activation_to_dnnl_algo(_activation_type));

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
            entry->gate_gate_proj = onednn_linear::create(eng,
                                                          dnnl::memory::data_type::f16,
                                                          sg_w_dt,
                                                          batch,
                                                          _hidden_size,
                                                          1,
                                                          -1,
                                                          t::with_sigmoid,
                                                          sg_w,
                                                          dnnl::memory(),
                                                          dnnl::memory());
        }

        // 4. Down (BinMul + Sum)
        auto down_w_dt = convert_data_type(addr.shared_weight[2]->get_layout().data_type);
        auto down_w = convert2dnnl(addr.shared_weight[2], {_shared_intermediate_size, _hidden_size}, dnnl::memory::format_tag::ba);
        auto down_s =
            addr.shared_scale[2]
                ? convert2dnnl(addr.shared_scale[2], {_shared_intermediate_size / _shared_down_group_size, _hidden_size}, dnnl::memory::format_tag::ab)
                : dnnl::memory();
        auto down_z = is_valid_zp(addr.shared_zp[2]) ? convert_zp2dnnl(addr.shared_zp[2], _shared_intermediate_size / _shared_down_group_size, _hidden_size, 0)
                                                     : dnnl::memory();
        entry->down_proj = onednn_linear::create(eng,
                                                 dnnl::memory::data_type::f16,
                                                 down_w_dt,
                                                 batch,
                                                 _shared_intermediate_size,
                                                 _hidden_size,
                                                 _shared_down_group_size,
                                                 t::with_bin_mul_sum,
                                                 down_w,
                                                 down_s,
                                                 down_z);

        _shared_kernels.add(batch, entry);
        return *entry;
    }

    cldnn::event::ptr execute_shared_expert(cldnn::stream& stream,
                                            typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                            scratch_buffers& scratch,
                                            size_t token_num,
                                            cldnn::event::ptr ret_event) {
        const int batch = static_cast<int>(token_num);
        auto& sh = get_shared_primitives(instance.get_network().get_engine(),
                                         scratch.moe_fusion_wei_addr,
                                         batch,
                                         !_gguf_sg_weights && instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config.has_zp);
        if (!sh.gate_proj.mm || !sh.up_proj.mm || !sh.down_proj.mm || !sh.gate_gate_proj.mm) {
            on_after_exec_sync(stream);
            return ret_event;
        }

        auto& dnn_stream = stream.get_onednn_stream();
        auto input_mem = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto output_mem = instance.output_memory_ptr(0);
        // Routed computation is complete; reuse its scratch without modifying the routing input.
        auto scalar_gate_mem = scratch.routing_weights;
        const std::array<const void*, 5> key{input_mem->buffer_ptr(),
                                             output_mem->buffer_ptr(),
                                             scratch.up->buffer_ptr(),
                                             scratch.gate->buffer_ptr(),
                                             scalar_gate_mem->buffer_ptr()};
        if (!sh.input_dnnl || sh.mem_key != key) {
            sh.input_dnnl = convert2dnnl(input_mem, {batch, _hidden_size}, dnnl::memory::format_tag::ab);
            sh.output_dnnl = convert2dnnl(output_mem, {batch, _hidden_size}, dnnl::memory::format_tag::ab);
            sh.up_dnnl = convert2dnnl(scratch.up, {batch, _shared_intermediate_size}, dnnl::memory::format_tag::ab);
            sh.gate_dnnl = convert2dnnl(scratch.gate, {batch, _shared_intermediate_size}, dnnl::memory::format_tag::ab);
            sh.scalar_gate_dnnl = convert2dnnl(scalar_gate_mem, {batch, 1}, dnnl::memory::format_tag::ab);
            sh.mem_key = key;
        }

        sh.up_proj.forward(dnn_stream, batch, sh.input_dnnl, sh.up_dnnl, dnnl::memory());
        sh.gate_proj.forward(dnn_stream, batch, sh.input_dnnl, sh.gate_dnnl, sh.up_dnnl);
        sh.gate_gate_proj.forward(dnn_stream, batch, sh.input_dnnl, sh.scalar_gate_dnnl, dnnl::memory());
        sh.down_proj.forward(dnn_stream, batch, sh.gate_dnnl, sh.output_dnnl, sh.scalar_gate_dnnl);

        // Include the shared expert's OneDNN work in OTD sync and in the returned completion event.
        on_after_exec_sync(stream);
        if (instance.needs_completion_event() || stream.get_sync_method() == SyncMethods::events) {
            ret_event = stream.enqueue_marker({}, instance.needs_completion_event());
        }
        return ret_event;
    }

    void save(BinaryOutputBuffer& ob) const override {
        PrimitiveImplOCL::save(ob);
        ob << force_gpu_mask_gen_prefill;
        ob << make_data(&prefill_impl, sizeof(prefill_impl));
        ob << make_data(&decode_impl, sizeof(decode_impl));
        ob << batched_gemv_threshold;
        ob << make_data(&shared_gemv, sizeof(shared_gemv)) << _shared_gate_up_group_size << _shared_down_group_size;
        ob << _has_shared_expert;
        routed_dispatch.save(ob);
        shared_dispatch.save(ob);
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
        ib >> batched_gemv_threshold;
        ib >> make_data(&shared_gemv, sizeof(shared_gemv)) >> _shared_gate_up_group_size >> _shared_down_group_size;
        ib >> _has_shared_expert;
        routed_dispatch.load(ib);
        shared_dispatch.load(ib);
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
        // Derive gpu_mask_gen_max_tokens without changing the serialized blob layout;
        // gate on has_stage() so pre-change blobs that omitted the mask-gen stage stay on CPU mask gen.
        const auto& mask_stage = uses_int3_gemm() ? int3_grouped_gemm_mask_gen : grouped_gemm_mask_gen;
        gpu_mask_gen_max_tokens =
            has_stage(mask_stage) ? compute_gpu_mask_gen_max_tokens(ib.get_engine().get_device_info(), static_cast<size_t>(cur_moe->_config.num_expert)) : 0;
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        auto cur_moe = make_deep_copy<moe_3gemm_swiglu_opt_impl>(this);
        cur_moe->_dnnl_weights = _dnnl_weights;
        cur_moe->_hidden_size = _hidden_size;
        cur_moe->_intermediate_size = _intermediate_size;
        cur_moe->_gate_up_group_size = _gate_up_group_size;
        cur_moe->_down_group_size = _down_group_size;
        cur_moe->_weight_provider = _weight_provider;  // shared across clones within the same network
        cur_moe->force_gpu_mask_gen_prefill = force_gpu_mask_gen_prefill;
        cur_moe->gpu_mask_gen_max_tokens = gpu_mask_gen_max_tokens;
        cur_moe->prefill_impl = prefill_impl;
        cur_moe->decode_impl = decode_impl;
        cur_moe->batched_gemv_threshold = batched_gemv_threshold;
        cur_moe->shared_gemv = shared_gemv;
        cur_moe->_has_shared_expert = _has_shared_expert;
        cur_moe->routed_dispatch = routed_dispatch;
        cur_moe->shared_dispatch = shared_dispatch;
        cur_moe->_shared_gate_up_group_size = _shared_gate_up_group_size;
        cur_moe->_shared_down_group_size = _shared_down_group_size;
        cur_moe->onednn_dyn_quan = onednn_dyn_quan;
        cur_moe->dyn_quan_threshold = dyn_quan_threshold;
        cur_moe->dyn_quan_group_sizes = dyn_quan_group_sizes;
        cur_moe->_activation_type = _activation_type;
        cur_moe->_gguf_sg_weights = _gguf_sg_weights;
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

        std::vector<BufferDescriptor> internal_buffers;
        // Prefill allocates max_topk * token_num rows for the gathered input and the GEMM outputs
        auto max_batch = has_shared_expert(params) ? (max_topk + 1) * token_num : max_topk * token_num;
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
        if ((_gguf_sg_weights ? is_grouped_gemm(select_impl(token_num)) : (is_grouped_gemm(prefill_impl) || is_grouped_gemm(decode_impl))) &&
            needs_gather_scratch(token_num)) {
            layout layout_unused(ov::Shape{1}, ov::element::i32, cldnn::format::bfyx);
            layout layout_token_idx(ov::Shape{token_num * max_topk}, ov::element::i32, cldnn::format::bfyx);
            internal_buffers.emplace_back(layout_token_idx, false);  // 7: flat token idx per expert (for gather)
            // int32_t end-offsets per expert for OneDNN grouped memory descriptor
            // offsets[e] = sum(n_0..n_e), the exclusive end index of expert e in the flat buffer
            layout layout_grouped_offsets(ov::Shape{expert_num}, ov::element::i32, cldnn::format::bfyx);
            internal_buffers.emplace_back(layout_grouped_offsets, false);  // 8: grouped end-offsets
            internal_buffers.emplace_back(layout_token_idx, false);        // 9: row_lut
            if (dyn_quan) {
                // Shared by the gate/up input and the down input, which is quantized after gate and up are done
                const size_t gate_up_groups = dyn_quan_groups(MoE3GemmDynQuan::Projection::GATE_UP);
                const size_t rows = token_num * max_topk;
                const size_t row_groups = std::max(gate_up_groups, dyn_quan_groups(MoE3GemmDynQuan::Projection::DOWN));
                internal_buffers.emplace_back(layout(ov::Shape{rows, row_groups}, ov::element::f16, cldnn::format::bfyx), false);  // 10
                // The scales of the hidden states quantized once per token, gathered into 10
                internal_buffers.emplace_back(layout(ov::Shape{token_num, gate_up_groups}, ov::element::f16, cldnn::format::bfyx), false);  // 11
            } else {
                internal_buffers.emplace_back(layout_unused, false);  // 10: no quantized GEMM input in this call
                internal_buffers.emplace_back(layout_unused, false);  // 11: no quantized hidden states in this call
            }
            if (uses_int3_gemm()) {
                const size_t rows = token_num * max_topk;
                const size_t max_tiles = MoE3GemmInt3Gemm::get_max_tiles(expert_num, rows);
                internal_buffers.emplace_back(layout(ov::Shape{max_tiles * 2}, ov::element::i32, cldnn::format::bfyx), false);  // 12
            }
        }

        if (_weight_provider->is_offloaded()) {
            // The slots keep the loaded experts between the executions, so they have fixed indices whatever the other buffers are
            const layout layout_unused(ov::Shape{1}, ov::element::i32, cldnn::format::bfyx);
            OPENVINO_ASSERT(internal_buffers.size() <= MOE_INTERNAL_BUFFER_OTD_SCALE_SLOTS, "MoE buffers overflow into the reserved OTD slot indices");
            while (internal_buffers.size() < MOE_INTERNAL_BUFFER_OTD_SCALE_SLOTS) {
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
                internal_buffers.push_back(slots(static_cast<size_t>(MOE3GemmInputIndex::SCALE_0) + 3 * i));  // 13-15: scales
            }
            for (size_t i = 0; i < 3; i++) {
                internal_buffers.push_back(slots(static_cast<size_t>(MOE3GemmInputIndex::ZP_0) + 3 * i));  // 16-18: zero points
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
        if (needs_gate_up_scratch(token_num)) {
            scratch.x = intermediates_memories[MOE_INTERNAL_BUFFER_GATE_UP_INPUT];
        }
        if (needs_gather_scratch(token_num) || (_has_shared_expert && instance.get_typed_desc<moe_3gemm_fused_compressed>()->_gguf_sg_weights)) {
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
        desc.arguments.reserve(inputs.size() + outputs.size() + scalar_inputs.size());
        args.inputs.reserve(inputs.size());
        args.outputs.reserve(outputs.size());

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

        auto event = stream.enqueue_kernel(*stage.kernel, desc, {}, events, needs_completion_event);
        static const bool trace_gguf_moe = std::getenv("OV_GPU_GGUF_MOE_TRACE") != nullptr;
        if (trace_gguf_moe) {
            std::cerr << "[MoE enqueue] " << instance.id() << ' ' << stage.kernel->get_id() << '\n';
        }
        return event;
    }

    static auto get_input_info(typed_primitive_inst<moe_3gemm_fused_compressed>& instance, int idx) {
        auto mem = instance.input_memory_ptr(idx);
        auto dep = instance.dependencies()[idx];
        auto layout = dep.first->get_impl_params()->get_output_layout(dep.second);
        return std::make_tuple(mem, layout);
    }

    // Batched GEMV path: handles any token_num >= 1 with the batched GEMV kernels of decode_impl (4-bit / 8-bit, or u3).
    // Each workgroup processes one (token, expert) pair. Avoids the gather/scatter/CPU-sync overhead of the prefill paths.
    // The shared expert (shared_gemv) takes one or more slots per token (MOE_SHARED_SPLIT) of the routed experts'
    // dispatches, or runs dispatches of its own whose output the reduction adds, or runs on OneDNN after the reduction.
    cldnn::event::ptr exec_batched_gemv(const std::vector<cldnn::event::ptr>& events,
                                        typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                        scratch_buffers& scratch,
                                        size_t token_num) {
        auto& stream = instance.get_network().get_stream();
        const auto expert_ids = get_batched_gemv_expert_ids(stream, instance, scratch, token_num);
        if (!expert_ids) {
            return exec_batched_gemv_fallback(events, stream, instance, scratch, token_num);
        }
        if (_gguf_sg_weights) {
            const auto& weights = scratch.moe_fusion_wei_addr.weight;
            const auto& routing_mem_ptr = scratch.topk_weights;
            const auto hidden_states_mem_ptr = instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
            const auto max_topk = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config.top_k;
            const auto final_hidden_states_mem_ptr = instance.output_memory_ptr(0);
            const size_t gu_base_groups = (static_cast<size_t>(_intermediate_size) / 16) * static_cast<size_t>(max_topk);
            const size_t gu_ks = static_cast<size_t>(moe_gguf_sg_choose_ksplit(gu_base_groups, static_cast<size_t>(_hidden_size) / 256));
            auto gate_up_event = execute_stage(events,
                                               instance,
                                               *gguf_sg_gate_up,
                                               {expert_ids, weights[0], weights[1], hidden_states_mem_ptr},
                                               {scratch.up},
                                               {static_cast<size_t>(_intermediate_size), gu_ks, static_cast<size_t>(max_topk) * token_num},
                                               {16, gu_ks, 1});
            const size_t dm_split_space = static_cast<size_t>(max_topk) * (static_cast<size_t>(_intermediate_size) / 256);
            const size_t dm_ks = static_cast<size_t>(moe_gguf_sg_choose_ksplit(static_cast<size_t>(_hidden_size) / 16, dm_split_space));
            auto down_merge_event = execute_stage({gate_up_event},
                                                  instance,
                                                  *gguf_sg_down_merge,
                                                  {scratch.up, weights[2], expert_ids, routing_mem_ptr},
                                                  {final_hidden_states_mem_ptr},
                                                  {static_cast<size_t>(_hidden_size), dm_ks, token_num},
                                                  {16, dm_ks, 1},
                                                  !_has_shared_expert && instance.needs_completion_event(),
                                                  {0});
            if (!_has_shared_expert)
                return down_merge_event;

            const size_t scalar_lws = static_cast<size_t>(moe_gguf_shared_scalar_lws(_hidden_size));
            auto scalar_event = execute_stage(events,
                                              instance,
                                              *gguf_sg_shared_gate_scalar,
                                              {hidden_states_mem_ptr, scratch.moe_fusion_wei_addr.shared_weight[3]},
                                              {scratch.routing_weights},
                                              {scalar_lws, token_num},
                                              {scalar_lws, 1});
            const size_t shared_gate_ks =
                static_cast<size_t>(moe_gguf_sg_choose_ksplit(static_cast<size_t>(_intermediate_size) / 16, static_cast<size_t>(_hidden_size) / 32));
            auto shared_gate_event =
                execute_stage(events,
                              instance,
                              *gguf_sg_shared_gate_up,
                              {scratch.moe_fusion_wei_addr.shared_weight[0], scratch.moe_fusion_wei_addr.shared_weight[1], hidden_states_mem_ptr},
                              {scratch.gate},
                              {static_cast<size_t>(_intermediate_size), shared_gate_ks, token_num},
                              {16, shared_gate_ks, 1});
            const size_t shared_down_ks =
                static_cast<size_t>(moe_gguf_sg_choose_ksplit(static_cast<size_t>(_hidden_size) / 16, static_cast<size_t>(_intermediate_size) / 32));
            return execute_stage({down_merge_event, shared_gate_event, scalar_event},
                                 instance,
                                 *gguf_sg_shared_down_merge,
                                 {scratch.gate, scratch.moe_fusion_wei_addr.shared_weight[2], scratch.routing_weights},
                                 {final_hidden_states_mem_ptr},
                                 {static_cast<size_t>(_hidden_size), shared_down_ks, token_num},
                                 {16, shared_down_ks, 1},
                                 instance.needs_completion_event(),
                                 {1});
        }

        GPU_DEBUG_TRACE_DETAIL << "\nexec_batched_gemv(): token_num=" << token_num << ", int3=" << gemv_int3(false) << ", has_shared=" << _has_shared_expert
                               << ", shared_gemv=" << static_cast<int>(shared_gemv) << std::endl;

        auto ret_event = exec_gemv(events, instance, scratch, token_num, expert_ids, false);
        if (shared_has_own_gemv()) {
            ret_event = exec_gemv({ret_event}, instance, scratch, token_num, expert_ids, true);
            return exec_batched_gemv_reduce(ret_event, instance, scratch, token_num, scratch.x);
        }
        const bool onednn_shared = shared_gemv == SharedGemv::onednn;
        ret_event = exec_batched_gemv_reduce(ret_event, instance, scratch, token_num, nullptr, !onednn_shared);
        if (onednn_shared) {
            // The shared expert's down projection adds to the output: the in-order queue runs it after the reduction, as on
            // the prefill paths
            return execute_shared_expert(stream, instance, scratch, token_num, ret_event);
        }
        return ret_event;
    }

    // gate_up_out = act(gate(x)) * up(x), down_out = down(gate_up_out) * routing weight, per (token, slot).
    // The routed experts' dispatches write scratch.up / scratch.y, the shared expert's own ones (shared_own) scratch.gate /
    // scratch.x, which the reduction adds.
    cldnn::event::ptr exec_gemv(const std::vector<cldnn::event::ptr>& events,
                                typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                const scratch_buffers& scratch,
                                size_t token_num,
                                const memory::ptr& expert_ids,
                                bool shared_own) const {
        const auto& dispatch = shared_own ? shared_dispatch : routed_dispatch;
        const auto& gate_up_out = shared_own ? scratch.gate : scratch.up;
        const auto& down_out = shared_own ? scratch.x : scratch.y;
        const auto& wei = scratch.moe_fusion_wei_addr;
        const auto add_weights = [&](std::vector<memory::ptr>& args, std::initializer_list<size_t> gemms, bool shared) {
            for (const size_t gemm : gemms) {
                args.insert(args.end(), {shared ? wei.shared_weight[gemm] : wei.weight[gemm], shared ? wei.shared_scale[gemm] : wei.scale[gemm]});
                if (dispatch.has_zp(gemm)) {
                    args.push_back(shared ? wei.shared_zp[gemm] : wei.zp[gemm]);
                }
            }
        };
        const auto run = [&](bool down, std::vector<memory::ptr> args, const memory::ptr& output, const std::vector<cldnn::event::ptr>& deps) {
            const size_t gemv = down ? 1 : 0;
            const size_t n = static_cast<size_t>(down ? _hidden_size : _intermediate_size);
            const size_t slots = token_num * dispatch.slots(gemv);
            auto& stage = *gemv_stage(*this, shared_own, down);
            if (gemv_int3(shared_own)) {
                constexpr size_t simd = MoE3GemmInt3Gemv::SIMD;
                constexpr size_t sgn = MoE3GemmInt3Gemv::SGN;
                return execute_stage(deps,
                                     instance,
                                     stage,
                                     std::move(args),
                                     {output},
                                     {simd, sgn, slots * (n / (sgn * dispatch.n_blocks(gemv)))},
                                     {simd, sgn, 1});
            }
            const size_t sg = get_gemv_subgroup_size(*instance.get_impl_params());
            return execute_stage(deps, instance, stage, std::move(args), {output}, {slots, sg, n / dispatch.n_blocks(gemv)}, {1, sg, SUBGROUP_NUM});
        };

        // The shared expert's own dispatches don't read their routed slots (top_k = 0): they take its weights too
        std::vector<memory::ptr> gate_up_args{expert_ids};
        add_weights(gate_up_args, {0, 1}, shared_own);
        if (dispatch.shared_slot()) {
            add_weights(gate_up_args, {0, 1}, true);
            gate_up_args.insert(gate_up_args.end(), {wei.shared_weight[3], scratch.routing_weights});  // shared_gate_out [token_num]
        }
        gate_up_args.push_back(instance.input_memory_ptr(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)));
        const auto gate_up_event = run(false, std::move(gate_up_args), gate_up_out, events);

        std::vector<memory::ptr> down_args{expert_ids};
        add_weights(down_args, {2}, shared_own);
        if (dispatch.shared_slot()) {
            add_weights(down_args, {2}, true);
        }
        down_args.insert(down_args.end(), {gate_up_out, scratch.topk_weights});
        if (dispatch.shared_slot()) {
            down_args.push_back(scratch.routing_weights);  // shared_gate_in [token_num]
        }
        return run(true, std::move(down_args), down_out, {gate_up_event});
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

    // Per-expert onednn loop for a batched GEMV step whose experts cannot all be leased at once, then the shared expert,
    // which the batched GEMV would have computed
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
            return execute_shared_expert(stream, instance, scratch, token_num, ret_event);
        }
        on_after_exec_sync(stream);
        return ret_event;
    }

    // Per-token reduction of the batched GEMV paths: final[t] = sum(scratch.y[t * REDUCE_COUNT .. (t+1) * REDUCE_COUNT - 1]),
    // plus shared_x[t], the output of the shared expert's own dispatches, if any
    cldnn::event::ptr exec_batched_gemv_reduce(cldnn::event::ptr dep,
                                               typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                               scratch_buffers& scratch,
                                               size_t token_num,
                                               const memory::ptr& shared_x = nullptr,
                                               bool is_final_stage = true) const {
        const auto& info = instance.get_impl_params()->get_device_info();
        const size_t subgroup_size = get_gemv_subgroup_size(*instance.get_impl_params());
        // The local size must divide hidden_size: drivers may reject non-uniform work-groups (-54).
        const size_t hidden_size = static_cast<size_t>(_hidden_size);
        size_t reduce_lws = std::min(static_cast<size_t>(info.max_work_group_size), size_t{1024}) / subgroup_size * subgroup_size;
        while (reduce_lws > 0 && hidden_size % reduce_lws != 0) {
            reduce_lws -= subgroup_size;
        }
        OPENVINO_ASSERT(reduce_lws > 0, "MoE mlp_reduce: hidden_size=", hidden_size, " is not a multiple of SUBGROUP_SIZE=", subgroup_size);
        std::vector<memory::ptr> inputs = {scratch.y};
        if (shared_x) {
            inputs.push_back(shared_x);
        }
        return execute_stage({dep},
                             instance,
                             shared_x ? *mlp_reduce_shared_input : *mlp_reduce,
                             inputs,
                             {instance.output_memory_ptr(0)},
                             {token_num, hidden_size},
                             {1, reduce_lws},
                             is_final_stage && instance.needs_completion_event());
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
        const auto weight_type = [&](MOE3GemmInputIndex input) {
            const auto dt = instance.input_memory_ptr(static_cast<size_t>(input))->get_layout().data_type;
            return _gguf_sg_weights ? (dt == data_types::ggufq4k ? dnnl::memory::data_type::s4 : dnnl::memory::data_type::s8) : convert_data_type(dt);
        };
        const auto gw_dt = weight_type(MOE3GemmInputIndex::WEIGHT_0);
        const auto uw_dt = weight_type(MOE3GemmInputIndex::WEIGHT_1);
        const auto dw_dt = weight_type(MOE3GemmInputIndex::WEIGHT_2);
        const int gate_up_group = _gguf_sg_weights ? gguf_moe_requant_group : _gate_up_group_size;
        const int down_group = _gguf_sg_weights ? gguf_moe_requant_group : _down_group_size;

        // Zero point presence and dtype are per GEMM: the dtype may differ from the weight dtype (u3 weights have u8 zp), and in
        // a mixed layer (u4 gate/up with u8 down, or asymmetric gate/up with symmetric down) from GEMM to GEMM.
        const std::array<MOE3GemmInputIndex, 3> zp_inputs{MOE3GemmInputIndex::ZP_0, MOE3GemmInputIndex::ZP_1, MOE3GemmInputIndex::ZP_2};
        std::array<bool, 3> has_zp{};
        std::array<dnnl::memory::data_type, 3> zp_dts{dnnl::memory::data_type::undef, dnnl::memory::data_type::undef, dnnl::memory::data_type::undef};
        for (size_t i = 0; !_gguf_sg_weights && i < zp_inputs.size(); i++) {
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

            gk->gate_pd = make_pd(K_gu, N_gu, gate_up_group, gw_dt, 0, gate_po);
            gk->gate_prim = dnnl::matmul(gk->gate_pd);
            gk->gate_has_post_ops = true;
            gk->gate_bin_po_idx = 1;  // eltwise is index 0, binary is index 1
        }
        gk->gate_scale_md = make_quant_md(num_experts, K_gu, gate_up_group, N_gu, dnnl::memory::data_type::f16);
        if (has_zp[0]) {
            gk->gate_zp_md = make_quant_md(num_experts, K_gu, _gate_up_group_size, N_gu, zp_dts[0]);
        }

        gk->up_pd = make_pd(K_gu, N_gu, gate_up_group, uw_dt, 1, dnnl::post_ops());
        gk->up_prim = dnnl::matmul(gk->up_pd);
        gk->up_scale_md = gk->gate_scale_md;
        if (has_zp[1]) {
            gk->up_zp_md = make_quant_md(num_experts, K_gu, _gate_up_group_size, N_gu, zp_dts[1]);
        }

        gk->down_pd = make_pd(K_d, N_d, down_group, dw_dt, 2, dnnl::post_ops());
        gk->down_prim = dnnl::matmul(gk->down_pd);
        gk->down_scale_md = make_quant_md(num_experts, K_d, down_group, N_d, dnnl::memory::data_type::f16);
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

        auto routing_mem_ptr = scratch.topk_weights;
        auto final_hidden_states_mem_ptr = instance.output_memory_ptr(0);
        auto get_best_lws = [](size_t hidden_size) {
            const size_t candidate[] = {128, 64, 32, 16, 8};
            for (size_t i = 0; i < sizeof(candidate) / sizeof(size_t); i++) {
                if (hidden_size % candidate[i] == 0) {
                    return candidate[i];
                }
            }
            OPENVINO_THROW("hidden_size=", hidden_size, " is not divisible by any of ", sizeof(candidate) / sizeof(size_t), " candidates");
        };
        auto lws_size = get_best_lws(_hidden_size);
        auto max_topk = static_cast<int64_t>(config.top_k);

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
            auto& dnnl_weights = _dnnl_weights[expert_no];

            // expert_mask
            expert_mask_gpu& expert_mask_mem = scratch.expert_masks[expert_no];
            copy_expert_mask_to_gpu(stream, expert_mask, expert_no, expert_mask_mem);

            auto n_token = static_cast<int>(expert_mask.batch[expert_no].size());

            // Be careful about possible overflow
            if (n_token > std::numeric_limits<int64_t>::max() / max_topk) {
                OPENVINO_THROW("n_token * max_topk overflow detected, n_token=", n_token, " max_topk=", max_topk);
            }

            int64_t routing_weights_size = static_cast<int64_t>(n_token * max_topk);
            onednn_kernel& kernel = get_kernel(n_token, static_cast<int>(expert_no), instance);

            // gather
            result_event = execute_stage({result_event},
                                         instance,
                                         *gather,
                                         {hidden_states_mem_ptr, routing_mem_ptr, expert_mask_mem.batch, expert_mask_mem.topk},
                                         {scratch.x, scratch.routing_weights},
                                         {static_cast<size_t>(n_token), static_cast<size_t>(_hidden_size)},
                                         {1, lws_size},
                                         instance.needs_completion_event());

            // up
            kernel.up.forward(dnn_stream,
                              n_token,
                              convert2dnnl(scratch.x, {static_cast<int64_t>(n_token), dnnl_weights[1].ic}, dnnl::memory::format_tag::ab),
                              convert2dnnl(scratch.up, {static_cast<int64_t>(n_token), _intermediate_size}, dnnl::memory::format_tag::ab),
                              dnnl::memory());
            // gate
            kernel.gate.forward(dnn_stream,
                                n_token,
                                convert2dnnl(scratch.x, {static_cast<int64_t>(n_token), dnnl_weights[0].ic}, dnnl::memory::format_tag::ab),
                                convert2dnnl(scratch.gate, {static_cast<int64_t>(n_token), _intermediate_size}, dnnl::memory::format_tag::ab),
                                convert2dnnl(scratch.up, {static_cast<int64_t>(n_token), _intermediate_size}, dnnl::memory::format_tag::ab));
            // down
            kernel.down.forward(dnn_stream,
                                n_token,
                                convert2dnnl(scratch.gate, {static_cast<int64_t>(n_token), _intermediate_size}, dnnl::memory::format_tag::ab),
                                convert2dnnl(scratch.y, {static_cast<int64_t>(n_token), _hidden_size}, dnnl::memory::format_tag::ab),
                                convert2dnnl(scratch.routing_weights, {routing_weights_size}, dnnl::memory::format_tag::a));
            // index_add
            result_event = execute_stage({result_event},
                                         instance,
                                         *scatter,
                                         {scratch.y, expert_mask_mem.batch},
                                         {final_hidden_states_mem_ptr},
                                         {static_cast<size_t>(n_token), static_cast<size_t>(_hidden_size)},
                                         {1, lws_size},
                                         true /*instance.needs_completion_event()*/);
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
                                                     MoeGemmImpl impl) {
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

        return exec_grouped_gemm_core(ret_event,
                                      stream,
                                      instance,
                                      scratch,
                                      impl,
                                      max_tokens_per_expert,
                                      _has_shared_expert || instance.needs_completion_event(),
                                      int3_tile_count);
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

    // Steps 2-6 of the grouped GEMM path. Expects the gather token list, the grouped end-offsets and row_lut
    // in the internal buffers, written by the CPU (exec_grouped_gemm_cpu_mask_gen) or GPU (exec_grouped_gemm_gpu_mask_gen) mask gen.
    // The int3_tile_count tiles of the u3 GEMMs are in MOE_INTERNAL_BUFFER_INT3_TILES too.
    cldnn::event::ptr exec_grouped_gemm_core(cldnn::event::ptr ret_event,
                                             cldnn::stream& stream,
                                             typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                             scratch_buffers& scratch,
                                             MoeGemmImpl impl,
                                             int max_tokens_per_expert,
                                             bool need_completion_event,
                                             size_t int3_tile_count = 0) {
        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;

        auto [hidden_states_mem_ptr, hidden_states_layout] = get_input_info(instance, static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES));
        auto token_num = get_seq_len(hidden_states_layout);
        const auto& intermediates_memories = instance.get_intermediates_memories();
        int total_gathered_tokens = static_cast<int>(token_num) * static_cast<int>(config.top_k);

        if (impl == MoeGemmImpl::int3_grouped_gemm) {
            ret_event = exec_int3_grouped_gemm(ret_event, instance, scratch, total_gathered_tokens, int3_tile_count);
        } else {
            ret_event = exec_onednn_grouped_gemm(ret_event, stream, instance, scratch, impl, total_gathered_tokens, max_tokens_per_expert);
        }

        // ----------------------------------------------------------------
        // Step 6: scatter_reduce – weighted accumulate into output
        // ----------------------------------------------------------------
        {
            const auto local_threads_count =
                MoeScatterReductionRowLut::get_dispatch(instance.get_impl_params()->get_device_info().max_work_group_size, static_cast<size_t>(_hidden_size))
                    .local_threads;

            ret_event = execute_stage(
                {ret_event},
                instance,
                *prefill_scatter_reduce_row_lut,
                {intermediates_memories[MOE_INTERNAL_BUFFER_DOWN_OUTPUT], scratch.topk_weights, intermediates_memories[MOE_INTERNAL_BUFFER_ROW_LUT]},
                {instance.output_memory_ptr(0)},
                {token_num * local_threads_count, 1, 1},
                {local_threads_count, 1, 1},
                need_completion_event);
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

    // Grouped GEMM with GPU mask gen, used for decode and small multi-token steps up to gpu_mask_gen_max_tokens.
    // The GPU mask gen writes the gather token list, the grouped end-offsets, row_lut and, for the u3 GEMMs, the
    // row tiles straight into the internal buffers, avoiding the host round-trip of exec_grouped_gemm_cpu_mask_gen.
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
        return exec_grouped_gemm_core(ret_event,
                                      stream,
                                      instance,
                                      scratch,
                                      impl,
                                      static_cast<int>(token_num),
                                      !_has_shared_expert && instance.needs_completion_event(),
                                      int3_tile_count);
    }

    void transcode_gguf_weights(const std::vector<cldnn::event::ptr>& events,
                                typed_primitive_inst<moe_3gemm_fused_compressed>& instance,
                                moe_fusion_weights_base_addr& addr) {
        auto& stream = instance.get_network().get_stream();
        auto& engine = instance.get_network().get_engine();
        OPENVINO_ASSERT(stream.get_queue_type() == QueueTypes::in_order, "GGUF MoE transcode requires an in-order queue");
        if (!_gguf_transcode_arena) {
            _gguf_transcode_arena = get_gguf_moe_transcode_arena(engine);
        }
        const auto& config = instance.get_typed_desc<moe_3gemm_fused_compressed>()->_config;
        const auto alloc_type = engine.get_preferred_memory_allocation_type();
        auto scratch_view = [&](memory::ptr& slot, const layout& layout) {
            if (!slot || slot->size() < layout.bytes_count()) {
                if (slot) {
                    stream.finish();
                }
                slot = engine.allocate_memory(layout, alloc_type, false);
            }
            return engine.reinterpret_buffer(*slot, layout);
        };
        const size_t count = _has_shared_expert ? gguf_transcode_stages.size() : 3;
        for (size_t idx = 0; idx < count; ++idx) {
            const bool shared = idx >= 3;
            const bool down = idx % 3 == 2;
            const size_t experts = shared ? 1 : config.num_expert;
            const size_t cols = down ? config.hidden_size : config.inter_size;
            const size_t reduction = down ? config.inter_size : config.hidden_size;
            const auto input = instance.input_memory_ptr(static_cast<size_t>(gguf_moe_projections[idx]));
            const ov::element::Type dt(input->get_layout().data_type);
            const layout weight_layout(ov::Shape{experts, cols, reduction}, dt == ov::element::ggufq4k ? data_types::i4 : data_types::i8, format::bfyx);
            const layout scale_layout(ov::Shape{experts, reduction / gguf_moe_requant_group, cols}, data_types::f16, format::bfyx);
            auto& weight = shared ? addr.shared_weight[idx - 3] : addr.weight[idx];
            auto& scale = shared ? addr.shared_scale[idx - 3] : addr.scale[idx];
            {
                std::lock_guard lock(_gguf_transcode_arena->mutex);
                auto& slot = _gguf_transcode_arena->streams[&stream];
                weight = scratch_view(slot.weights[idx], weight_layout);
                scale = scratch_view(slot.scales[idx], scale_layout);
            }
            execute_stage(events,
                          instance,
                          *gguf_transcode_stages[idx],
                          {input},
                          {weight, scale},
                          {align_to(cols, size_t{gguf_moe_transcode_subgroup}), reduction / ov::element::gguf_block_elem_count(dt), experts},
                          {gguf_moe_transcode_subgroup, 1, 1});
        }
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& ins) override {
        OV_ITT_SCOPED_TASK(ov::intel_gpu::itt::domains::intel_gpu_plugin, openvino::itt::handle("moe_3gemm_swiglu_opt_impl::execute"));
        auto& instance = reinterpret_cast<typed_primitive_inst<moe_3gemm_fused_compressed>&>(ins);
        auto cur_moe = instance.get_typed_desc<moe_3gemm_fused_compressed>();
        const auto& config = cur_moe->_config;
        auto& cur_net = instance.get_network();
        auto& stream = cur_net.get_stream();

        OPENVINO_ASSERT(_weight_provider, "expert weight provider not initialized");

        cldnn::event::ptr ret_env = nullptr;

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
        if (impl == MoeGemmImpl::batched_gemv || impl == MoeGemmImpl::int3_batched_gemv) {
            return exec_batched_gemv(events, instance, scratch, token_num);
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
            if (_gguf_sg_weights) {
                transcode_gguf_weights(events, instance, scratch.moe_fusion_wei_addr);
            }
            ret_env = use_gpu_mask_gen ? exec_grouped_gemm_gpu_mask_gen(events, stream, instance, scratch, impl)
                                       : exec_grouped_gemm_cpu_mask_gen(events, stream, instance, scratch, impl);
        } else {
            ret_env = exec_per_expert_onednn_linear(events, stream, instance, scratch);
        }

        if (_has_shared_expert) {
            if (is_grouped_gemm(impl)) {
                if (use_gpu_mask_gen && !_gguf_sg_weights) {
                    // GPU mask gen stays on the in-order device queue: enforce ordering between OCL scatter_reduce
                    // and OneDNN shared-expert down_proj (sum post-op) on the device without stalling the host thread.
                    stream.enqueue_barrier();
                } else if (ret_env) {
                    ret_env->wait();
                }
            }
            return execute_shared_expert(stream, instance, scratch, token_num, ret_env);
        }
        // In OTD mode the prefill paths interleave OCL kernels with OneDNN matmuls on the same
        // in-order queue; flush only in OTD mode so subsequent graph nodes see completed writes.
        on_after_exec_sync(stream);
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
