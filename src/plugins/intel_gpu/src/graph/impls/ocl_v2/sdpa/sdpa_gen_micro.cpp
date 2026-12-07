// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
// clang-format off
// Put this file at first to avoid incorrect header files includes order.
// For example, intel_gpu/runtime/utils.hpp will causes compiling error in hash<dnnl::impl::primitive_hashing::key_t>
#include "sdpa_gen_micro.hpp"
#include "paged_attention_opt.hpp"

#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "openvino/core/type/float16.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "ocl_v2/utils/jitter.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "paged_attention_inst.h"
#include "sdpa_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "openvino/core/validation_util.hpp"
// clang-format on
namespace ov::intel_gpu::ocl {
namespace {
size_t get_subgroup_size(gpu_arch arch) {
    switch (arch) {
    case gpu_arch::gen9:
    case gpu_arch::gen11:
    case gpu_arch::xe_lp:
    case gpu_arch::xe_hp:
    case gpu_arch::xe_hpg:
        return 8;
    default:
        return 16;
    }
}

// Host payload (cross-thread argument bytes) of the sdpa_micro kernel; needs ~140 bytes at least.
constexpr int host_argument_bytes = 256;

inline size_t get_d_max(size_t head_size) {
    for (size_t i = 32; i <= 1024; i *= 2) {
        if (head_size <= i) {
            return i;
        }
    }
    return head_size;
}

micro::Type convert_type(ov::element::Type t) {
    switch (t) {
    case ov::element::f32:
        return micro::Type::f32;
    case ov::element::f16:
        return micro::Type::f16;
    case ov::element::bf16:
        return micro::Type::bf16;
    case ov::element::i8:
        return micro::Type::s8;
    case ov::element::u8:
        return micro::Type::u8;
    case ov::element::i32:
        return micro::Type::s32;
    case ov::element::u4:
        return micro::Type::u4;
    case ov::element::i4:
        return micro::Type::s4;
    default:
        break;
    }
    OPENVINO_THROW("Unsupported element type: ", t);
}

JitConstants unit_parameters(const std::string& prefix) {
    JitConstants definitions({});
    for (size_t i = 0; i < 4; i++) {
        definitions.make(prefix + "_B" + std::to_string(i), 1);
        definitions.make(prefix + "_SB" + std::to_string(i), 1);
    }

    return definitions;
}

JitConstants convert_strides(std::string target_prefix, std::string source_prefix, const std::vector<int64_t> order) {
    JitConstants definitions({});

    std::vector<std::string> target_stride_definitions = {
        target_prefix + "_S0",
        target_prefix + "_S1",
        target_prefix + "_S2",
        target_prefix + "_S3",
    };

    std::vector<std::string> source_stride_definitions = {
        source_prefix + "_BATCH_PITCH",
        source_prefix + "_FEATURE_PITCH",
        source_prefix + "_Y_PITCH",
        source_prefix + "_X_PITCH",
    };

    std::vector<std::string> target_size_definitions = {
        target_prefix + "_D0",
        target_prefix + "_D1",
        target_prefix + "_D2",
        target_prefix + "_D3",
    };

    std::vector<std::string> source_size_definitions = {
        source_prefix + "_BATCH_NUM",
        source_prefix + "_FEATURE_NUM",
        source_prefix + "_SIZE_Y",
        source_prefix + "_SIZE_X",
    };

    for (size_t i = 0; i < target_stride_definitions.size(); i++) {
        definitions.make(target_stride_definitions[i], source_stride_definitions[order[i]]);
        definitions.make(target_size_definitions[i], source_size_definitions[order[i]]);
    }

    return definitions;
}

inline size_t micro_get_num_heads(const kernel_impl_params& params, size_t qkv_idx) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        switch (qkv_idx) {
        case 0:
            return desc->heads_num;
        case 1:
            return desc->kv_heads_num;
        case 2:
            return desc->kv_heads_num;
        default:
            OPENVINO_THROW("Invalid qkv index for paged attention");
        }
    } else {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        switch (qkv_idx) {
        case 0: {
            const auto num_heads = get_num_heads(params.input_layouts[0], extend_order_in_num_heads_dim(desc->input_q_transpose_order));
            return ensure_positive_dim(num_heads, "number of heads for Q");
        }
        case 1: {
            const auto num_heads = get_num_heads(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
            return ensure_positive_dim(num_heads, "number of heads for K");
        }
        case 2: {
            const auto num_heads = get_num_heads(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
            return ensure_positive_dim(num_heads, "number of heads for V");
        }
        default:
            OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
        }
    }
    OPENVINO_THROW("[GPU] Invalid qkv index in micro_get_num_heads");
}

inline size_t micro_get_head_size(const kernel_impl_params& params, size_t qkv_idx) {
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        switch (qkv_idx) {
        case 0:
            return desc->k_head_size;
        case 1:
            return desc->k_head_size;
        case 2:
            return desc->v_head_size;
        default:
            OPENVINO_THROW("Invalid qkv index for paged attention");
        }
    } else {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        if (qkv_idx != 0 && desc->is_kv_compressed && data_type_traits::is_i4_u4(desc->quantization_attributes.quantization_dt)) {
            const auto& order = qkv_idx == 1 ? desc->input_k_transpose_order : desc->input_v_transpose_order;
            return get_head_size(params.input_layouts[qkv_idx], extend_order_in_num_heads_dim(order)) * 2;
        }

        switch (qkv_idx) {
        case 0: {
            const auto head_size = get_head_size(params.input_layouts[0], extend_order_in_num_heads_dim(desc->input_q_transpose_order));
            return ensure_positive_dim(head_size, "head size for Q");
        }
        case 1: {
            const auto head_size = get_head_size(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
            return ensure_positive_dim(head_size, "head size for K");
        }
        case 2: {
            const auto head_size = get_head_size(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
            return ensure_positive_dim(head_size, "head size for V");
        }
        default:
            OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
        }
    }
    OPENVINO_THROW("[GPU] Invalid qkv index in micro_get_head_size");
}

inline ov::Dimension micro_get_seq_length(const kernel_impl_params& params, int32_t qkv_idx) {
    if (qkv_idx < 0 || qkv_idx > 2) {
        OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
    }
    if (params.is_type<paged_attention>()) {
        return ov::Dimension(params.input_layouts[qkv_idx].get_partial_shape()[0]);
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    switch (qkv_idx) {
    case 0:
        return get_seq_length(params.input_layouts[0], extend_order_in_num_heads_dim(desc->input_q_transpose_order));
    case 1:
        return get_seq_length(params.input_layouts[1], extend_order_in_num_heads_dim(desc->input_k_transpose_order));
    case 2:
        return get_seq_length(params.input_layouts[2], extend_order_in_num_heads_dim(desc->input_v_transpose_order));
    default:
        OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
    }
    return ov::Dimension();
}

inline ov::Dimension micro_get_aligned_seq_length(const kernel_impl_params& params, int32_t qkv_idx, int64_t target_seq_len_block_size = 16) {
    if (qkv_idx < 0 || qkv_idx > 2) {
        OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
    }
    if (params.is_type<paged_attention>()) {
        const auto desc = params.typed_desc<paged_attention>();
        const auto& input_mem = params.memory_deps;
        const auto subsequence_begins_mem = input_mem.at(paged_attention::PagedAttentionInputIdx::SUBSEQUENCE_BEGINS);
        mem_lock<int32_t, mem_lock_type::read> subsequence_begins_mem_lock(subsequence_begins_mem, *params.strm);
        auto aligned_seq_len = 0;
        for (size_t i = 0; i < subsequence_begins_mem_lock.size() - 1; i++) {
            auto prompt_length = subsequence_begins_mem_lock[i + 1] - subsequence_begins_mem_lock[i];
            aligned_seq_len += align_to(prompt_length, target_seq_len_block_size);
        }
        return aligned_seq_len;
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    switch (qkv_idx) {
    case 0:
        return get_seq_length(params.input_layouts[0], desc->input_q_transpose_order);
    case 1:
        return get_seq_length(params.input_layouts[1], desc->input_k_transpose_order);
    case 2:
        return get_seq_length(params.input_layouts[2], desc->input_v_transpose_order);
    default:
        OPENVINO_THROW("Invalid qkv index for scaled dot product attention");
    }
    return ov::Dimension();
}

inline size_t micro_get_input_num(const kernel_impl_params& params, const sdpa_configuration& config) {
    auto data_inputs_num = config.input_num;
    bool is_paged_attention = params.is_type<paged_attention>();
    if (!is_paged_attention) {
        auto desc = params.typed_desc<scaled_dot_product_attention>();
        data_inputs_num = get_data_inputs_num(*desc);
    }
    return data_inputs_num;
}

inline size_t micro_get_key_cache_id(const kernel_impl_params& params) {
    if (params.is_type<paged_attention>()) {
        const size_t key_cache_id = 3;  // Key cache inputs
        return key_cache_id;
    }
    auto desc = params.typed_desc<scaled_dot_product_attention>();
    return get_key_cache_id(*desc);
}

inline size_t micro_get_value_cache_id(const kernel_impl_params& params) {
    if (params.is_type<paged_attention>()) {
        const size_t value_cache_id = 4;  // Value cache inputs
        return value_cache_id;
    }
    auto desc = params.typed_desc<scaled_dot_product_attention>();
    return get_value_cache_id(*desc);
}

inline bool micro_is_v_transposed(const kernel_impl_params& params) {
    if (params.is_type<paged_attention>()) {
        return false;
    }

    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    if (desc->input_v_transpose_order.empty()) {
        return false;
    }
    const auto order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);
    return order[2] == 3 && order[3] == 2;
}

struct sdpa_config_t {
    int unroll_m_kq, unroll_n_kq;  // Subgroup tile sizes for K*Q GEMM
    int unroll_m_vs, unroll_n_vs;  // Subgroup tile sizes for V*S GEMM
    int wg_m_kq, wg_n_kq;          // Workgroup configuration for K*Q GEMM
    int wg_m_vs, wg_n_vs;          // Workgroup configuration for V*S GEMM
};

// Kernel configurations:
//  h<N> -- maximum head size = N
//  s<M> -- target sequence length = M
//   2nd -- second token (thin Q)
//    pa -- paged attention
sdpa_config_t xehpg_h32_pa = {16, 16, 16, 16, 2, 8, 2, 8};
sdpa_config_t xehpg_h32 = {32, 16, 16, 16, 2, 16, 2, 16};
sdpa_config_t xehpg_h32_s256 = {16, 16, 16, 16, 2, 8, 2, 8};
sdpa_config_t xehpg_h32_s64 = {16, 16, 16, 8, 4, 4, 2, 8};
sdpa_config_t xehpg_h32_s32 = {8, 8, 8, 8, 4, 4, 4, 4};
sdpa_config_t xehpg_h32_2nd = {8, 32, 16, 8, 8, 1, 2, 4};

sdpa_config_t xehpg_q_h32 = {32, 16, 16, 16, 2, 8, 2, 8};
sdpa_config_t xehpg_q_h32_2nd = {32, 16, 8, 8, 8, 1, 4, 2};

sdpa_config_t xehpg_h64_pa = {16, 16, 16, 16, 4, 8, 4, 8};
sdpa_config_t xehpg_h64 = {32, 16, 16, 16, 4, 8, 4, 8};
sdpa_config_t xehpg_h64_s128 = {16, 16, 16, 16, 4, 8, 4, 8};
sdpa_config_t xehpg_h64_s64 = {32, 16, 16, 8, 8, 4, 4, 8};
sdpa_config_t xehpg_h64_2nd = {8, 16, 16, 8, 8, 1, 4, 2};

sdpa_config_t xehpg_q_h64 = {32, 16, 16, 16, 4, 8, 4, 8};
sdpa_config_t xehpg_q_h64_s128 = {16, 16, 16, 8, 8, 4, 4, 8};
sdpa_config_t xehpg_q_h64_s64 = {32, 8, 32, 8, 2, 8, 2, 8};
sdpa_config_t xehpg_q_h64_s32 = {8, 8, 16, 8, 4, 8, 4, 8};

sdpa_config_t xehpg_q_h64_s64_2nd = {8, 8, 8, 8, 8, 2, 8, 2};
sdpa_config_t xehpg_q_h64_s128_2nd = {16, 8, 8, 8, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h64_2nd = {16, 16, 8, 8, 16, 2, 8, 4};

sdpa_config_t xehpg_h128_pa = {16, 16, 16, 16, 8, 2, 8, 2};
sdpa_config_t xehpg_h128 = {16, 16, 32, 8, 8, 2, 4, 4};
sdpa_config_t xehpg_h128_s32 = {16, 16, 16, 8, 16, 2, 8, 4};
sdpa_config_t xehpg_h128_2nd = {8, 16, 16, 8, 16, 1, 8, 2};

sdpa_config_t xehpg_q_h128 = {8, 32, 16, 32, 8, 2, 8, 2};
sdpa_config_t xehpg_q_h128_s64 = {8, 8, 16, 8, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h128_s512 = {16, 16, 16, 16, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h128_2nd = {32, 16, 16, 8, 16, 1, 8, 2};
sdpa_config_t xehpg_q_h128_s96_2nd = {8, 8, 8, 8, 16, 2, 16, 2};

sdpa_config_t xehpg_h256_pa = {16, 16, 16, 16, 16, 2, 16, 2};
sdpa_config_t xehpg_h256 = {16, 16, 32, 8, 16, 2, 8, 4};
sdpa_config_t xehpg_h256_s128 = {8, 16, 32, 16, 8, 4, 8, 4};
sdpa_config_t xehpg_h256_s32 = {8, 16, 32, 8, 16, 2, 8, 4};

sdpa_config_t xehpg_q_h256 = {16, 16, 64, 8, 8, 4, 4, 8};
sdpa_config_t xehpg_q_h256_s512 = {16, 16, 32, 16, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h256_s64 = {8, 8, 32, 8, 8, 4, 8, 4};

sdpa_config_t xehpg_h256_2nd = {8, 8, 16, 8, 16, 1, 16, 1};
sdpa_config_t xehpg_h256_s64_2nd = {16, 8, 16, 8, 16, 1, 16, 1};
sdpa_config_t xehpg_h256_s32_2nd = {16, 16, 32, 8, 16, 1, 8, 2};

sdpa_config_t xehpg_q_h256_2nd = {32, 8, 32, 8, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h256_s96_2nd = {8, 8, 16, 8, 16, 2, 16, 2};

sdpa_config_t xehpg_q_h512_s64 = {8, 8, 64, 8, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h512_s128 = {8, 16, 32, 16, 16, 2, 16, 2};
sdpa_config_t xehpg_q_h512_s256 = {16, 8, 64, 8, 8, 4, 8, 4};
sdpa_config_t xehpg_q_h512 = {8, 16, 64, 8, 16, 2, 8, 4};

sdpa_config_t xehpg_q_h512_s64_2nd = {8, 16, 32, 8, 32, 1, 16, 2};
sdpa_config_t xehpg_q_h512_s256_2nd = {16, 8, 32, 8, 16, 2, 16, 2};
sdpa_config_t xehpg_q_h512_2nd = {16, 8, 16, 8, 32, 1, 32, 1};

sdpa_config_t xehpg_h512_pa = {16, 16, 16, 16, 32, 1, 32, 1};
sdpa_config_t xehpg_h512 = {8, 16, 32, 16, 16, 2, 16, 2};
sdpa_config_t xehpg_h512_2nd = {8, 8, 32, 8, 16, 1, 16, 1};

sdpa_config_t xehpc_h32_pa = {16, 16, 16, 16, 4, 4, 4, 4};
sdpa_config_t xehpc_h32 = {16, 64, 32, 16, 4, 2, 1, 8};
sdpa_config_t xehpc_h32_s32 = {16, 16, 16, 16, 2, 4, 2, 4};
sdpa_config_t xehpc_h32_2nd = {16, 64, 16, 16, 8, 1, 2, 4};

sdpa_config_t xehpc_h64_pa = {16, 16, 16, 16, 4, 4, 4, 4};
sdpa_config_t xehpc_h64_pa_2nd = {16, 16, 16, 16, 16, 2, 16, 2};
sdpa_config_t xehpc_h64 = {16, 64, 32, 16, 8, 2, 2, 8};
sdpa_config_t xehpc_h64_s64 = {32, 32, 32, 16, 4, 2, 2, 4};
sdpa_config_t xehpc_h64_s32 = {16, 16, 16, 16, 4, 2, 4, 2};
sdpa_config_t xehpc_h64_2nd = {32, 32, 32, 16, 4, 1, 2, 2};
sdpa_config_t xehpc_h64_s64_2nd = {16, 16, 16, 16, 4, 1, 4, 1};

sdpa_config_t xehpc_q_h64_s64 = {16, 16, 16, 16, 4, 4, 4, 4};
sdpa_config_t xehpc_q_h64_s384 = {16, 64, 16, 32, 8, 2, 4, 4};
sdpa_config_t xehpc_q_h64_s1024 = {16, 64, 16, 16, 16, 1, 4, 4};
sdpa_config_t xehpc_q_h64 = {16, 64, 16, 32, 8, 1, 4, 2};

sdpa_config_t xehpc_q_h64_s96_2nd = {16, 16, 16, 16, 8, 1, 4, 1};
sdpa_config_t xehpc_q_h64_s256_2nd = {16, 16, 16, 16, 16, 1, 16, 1};
sdpa_config_t xehpc_q_h64_s1152_2nd = {16, 16, 16, 16, 16, 1, 16, 1};
sdpa_config_t xehpc_q_h64_2nd = {64, 16, 16, 16, 16, 2, 16, 2};

sdpa_config_t xehpc_h128_pa = {16, 16, 16, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_h128 = {16, 64, 32, 16, 16, 2, 4, 8};
sdpa_config_t xehpc_h128_s64 = {16, 32, 32, 32, 4, 2, 4, 2};
sdpa_config_t xehpc_h128_s32 = {16, 16, 16, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_h128_2nd = {32, 32, 32, 16, 8, 1, 4, 2};

sdpa_config_t xehpc_q_h128 = {16, 64, 16, 32, 16, 1, 8, 2};
sdpa_config_t xehpc_q_h128_s32 = {16, 16, 16, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_q_h128_s128 = {16, 16, 16, 16, 8, 4, 8, 4};
sdpa_config_t xehpc_q_h128_s128_integrated = {16, 16, 16, 16, 8, 2, 8, 2};

sdpa_config_t xehpc_q_h128_2nd = {16, 16, 16, 16, 16, 1, 16, 1};
sdpa_config_t xehpc_q_h128_2nd_integrated = {16, 16, 16, 16, 8, 1, 8, 1};
sdpa_config_t xehpc_q_h128_s96_2nd = {16, 16, 16, 16, 8, 1, 8, 1};
sdpa_config_t xehpc_q_h128_s512_2nd = {16, 16, 16, 16, 16, 2, 8, 2};

sdpa_config_t xehpc_h256_pa = {16, 16, 16, 16, 16, 2, 16, 2};
sdpa_config_t xehpc_h256 = {16, 32, 32, 32, 8, 4, 8, 4};
sdpa_config_t xehpc_h256_s64 = {16, 32, 32, 32, 8, 1, 8, 1};
sdpa_config_t xehpc_h256_2nd = {16, 16, 16, 16, 16, 1, 16, 1};

sdpa_config_t xehpc_h512_pa = {16, 16, 32, 16, 16, 2, 16, 2};
sdpa_config_t xehpc_h512 = {32, 16, 64, 16, 8, 4, 8, 4};
sdpa_config_t xehpc_h512_s64 = {16, 16, 64, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_h512_s128_2nd = {16, 16, 64, 16, 8, 1, 8, 1};
sdpa_config_t xehpc_h512_s512_2nd = {32, 16, 64, 16, 16, 1, 16, 1};
sdpa_config_t xehpc_h512_s1024_2nd = {64, 16, 32, 16, 16, 2, 16, 2};
sdpa_config_t xehpc_h512_2nd = {32, 16, 64, 16, 16, 1, 16, 1};

sdpa_config_t xehpc_h512_integrated = {16, 16, 32, 16, 16, 1, 16, 1};
sdpa_config_t xehpc_h512_s128_integrated = {16, 16, 64, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_h512_s256_2nd_integrated = {16, 16, 64, 16, 8, 1, 8, 1};
sdpa_config_t xehpc_h512_s1024_2nd_integrated = {16, 16, 64, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_h512_2nd_integrated = {16, 16, 64, 16, 16, 2, 16, 2};

sdpa_config_t xehpc_q_h512_s64_2nd_integrated = {16, 32, 64, 32, 16, 2, 8, 2};
sdpa_config_t xehpc_q_h512_s128_2nd_integrated = {16, 16, 64, 16, 8, 1, 32, 1};
sdpa_config_t xehpc_q_h512_s256_2nd_integrated = {16, 32, 64, 32, 16, 2, 8, 2};
sdpa_config_t xehpc_q_h512_s512_2nd_integrated = {16, 16, 64, 16, 4, 4, 8, 4};
sdpa_config_t xehpc_q_h512_s1024_2nd_integrated = {16, 16, 64, 16, 16, 1, 16, 1};
sdpa_config_t xehpc_q_h512_2nd_integrated = {32, 16, 64, 16, 8, 1, 16, 1};

sdpa_config_t xehpc_q_h512_integrated = {16, 32, 32, 32, 16, 1, 16, 1};

sdpa_config_t xehpc_q_h512 = {16, 32, 64, 16, 16, 2, 8, 4};
sdpa_config_t xehpc_q_h512_s128 = {16, 16, 64, 16, 8, 2, 8, 2};

sdpa_config_t xehpc_q_h512_s512_2nd = {16, 16, 64, 16, 8, 2, 8, 2};
sdpa_config_t xehpc_q_h512_s1024_2nd = {64, 16, 64, 16, 16, 2, 16, 2};
sdpa_config_t xehpc_q_h512_2nd = {16, 16, 64, 16, 16, 2, 16, 2};

sdpa_config_t xe2_q_h64 = {16, 64, 16, 32, 16, 1, 8, 2};
sdpa_config_t xe2_q_h64_s1024_integrated = {16, 64, 16, 32, 8, 4, 4, 8};
sdpa_config_t xe2_q_h64_s512 = {16, 64, 16, 32, 8, 4, 4, 8};
sdpa_config_t xe2_q_h64_s384 = {16, 64, 16, 16, 16, 1, 4, 4};
sdpa_config_t xe2_q_h64_s128 = {16, 64, 16, 32, 8, 1, 4, 2};
sdpa_config_t xe2_q_h64_s128_integrated = {16, 16, 16, 16, 4, 4, 4, 4};
sdpa_config_t xe2_q_h64_s32 = {16, 16, 16, 16, 4, 4, 4, 4};

sdpa_config_t xe2_q_h64_2nd = {16, 16, 16, 16, 16, 1, 8, 1};
sdpa_config_t xe2_q_h64_2nd_integrated = {16, 16, 16, 16, 8, 1, 8, 1};
sdpa_config_t xe2_q_h64_s96_2nd_integrated = {16, 16, 16, 16, 8, 1, 4, 1};
sdpa_config_t xe2_q_h64_s384_2nd_integrated = {64, 16, 16, 16, 4, 1, 4, 1};
sdpa_config_t xe2_q_h64_s64_2nd = {16, 16, 16, 16, 4, 2, 4, 2};
sdpa_config_t xe2_q_h64_s128_2nd = {16, 16, 16, 16, 8, 2, 8, 2};
sdpa_config_t xe2_q_h64_s384_2nd = {16, 16, 16, 16, 16, 1, 4, 1};
sdpa_config_t xe2_q_h64_s512_2nd = {64, 16, 16, 16, 8, 1, 8, 1};
sdpa_config_t xe2_q_h64_s768_2nd = {64, 16, 16, 16, 16, 1, 8, 1};

sdpa_config_t xe2_q_h256 = {16, 64, 16, 32, 32, 1, 16, 2};
sdpa_config_t xe2_q_h256_s384 = {16, 32, 32, 32, 8, 2, 8, 2};
sdpa_config_t xe2_q_h256_s128 = {16, 32, 32, 32, 8, 1, 8, 1};
sdpa_config_t xe2_q_h256_s128_integrated = {16, 32, 32, 32, 8, 2, 8, 2};
sdpa_config_t xe2_q_h256_s64_integrated = {16, 16, 16, 16, 16, 1, 16, 1};
sdpa_config_t xe2_q_h256_s64 = {16, 32, 64, 16, 8, 2, 4, 4};

sdpa_config_t xe2_q_h256_2nd_integrated = {32, 16, 64, 16, 4, 1, 4, 1};
sdpa_config_t xe2_q_h256_s1152_2nd_integrated = {16, 16, 64, 16, 4, 1, 4, 1};
sdpa_config_t xe2_q_h256_s768_2nd_integrated = {64, 16, 16, 16, 16, 1, 16, 1};
sdpa_config_t xe2_q_h256_s512_2nd_integrated = {32, 32, 32, 16, 16, 1, 8, 2};
sdpa_config_t xe2_q_h256_s384_2nd_integrated = {16, 16, 16, 16, 16, 1, 16, 1};

// Native Xe3p configurations from oneDNN SDPA's config catalog. OpenVINO does
// not distinguish FMA and systolic configurations during config selection, so
// FMA/f32 labels below preserve source catalog provenance.
sdpa_config_t xe3_fma_h32 = {16, 16, 16, 16, 2, 2, 2, 2};
sdpa_config_t xe3_h64 = {32, 32, 32, 32, 2, 4, 2, 4};
sdpa_config_t xe3_q_h64 = {32, 32, 32, 16, 4, 2, 2, 4};
sdpa_config_t xe3_fma_h64_2nd = {16, 16, 16, 16, 8, 4, 8, 4};
sdpa_config_t xe3_fma_q_h32_2nd = {16, 16, 16, 16, 2, 2, 2, 2};
sdpa_config_t xe3_fma_q_h64_2nd = {16, 16, 16, 16, 8, 4, 8, 4};
sdpa_config_t xe3_fma_h32_pa = {16, 16, 16, 16, 2, 2, 2, 2};

// PagedAttention generate_mixed block-size-16 records.
sdpa_config_t xe3_h64_pa = {16, 16, 16, 16, 4, 4, 4, 4};

sdpa_config_t xe3_h128 = {32, 32, 32, 32, 4, 4, 4, 4};
sdpa_config_t xe3_h128_pa_sw0 = {16, 16, 16, 16, 8, 1, 8, 1};
sdpa_config_t xe3_h128_pa = {16, 16, 16, 16, 16, 4, 16, 4};
sdpa_config_t xe3_h128_2nd = {32, 32, 32, 32, 4, 1, 4, 1};
sdpa_config_t xe3_q_h128 = {32, 32, 32, 16, 8, 2, 4, 4};
sdpa_config_t xe3_q_h128_2nd = {32, 32, 32, 32, 4, 1, 4, 1};

// Zero-spill discrete Xe3p systolic prefill configurations.
sdpa_config_t xe3p_discrete_h64 = {64, 32, 32, 16, 4, 1, 2, 2};
sdpa_config_t xe3p_discrete_h64_pa = {64, 32, 32, 16, 4, 4, 2, 8};
sdpa_config_t xe3p_discrete_h96 = {64, 32, 32, 32, 4, 4, 4, 4};
sdpa_config_t xe3p_discrete_h128 = {64, 32, 32, 32, 4, 4, 4, 4};
sdpa_config_t xe3p_discrete_h256 = {32, 32, 32, 32, 8, 2, 8, 2};
sdpa_config_t xe3_h256_2nd = {32, 32, 32, 32, 8, 1, 8, 1};
sdpa_config_t xe3_h256_pa = {16, 16, 16, 16, 16, 1, 16, 1};
sdpa_config_t xe3_q_h256 = {32, 32, 32, 32, 8, 2, 8, 2};
sdpa_config_t xe3_q_h256_2nd = {32, 32, 32, 32, 8, 1, 8, 1};

sdpa_config_t xe2_h256_pa_mixed = {16, 32, 32, 32, 8, 2, 8, 2};

sdpa_config_t xe3_h512 = {32, 16, 32, 16, 16, 2, 16, 2};
sdpa_config_t xe3_h512_pa = {16, 16, 16, 16, 16, 2, 16, 2};
sdpa_config_t xe3_h512_2nd = {32, 16, 32, 16, 16, 1, 16, 1};
sdpa_config_t xe3_fma_q_h512 = {16, 16, 32, 16, 16, 1, 16, 1};
sdpa_config_t xe3_fma_f32_q_h512_2nd = {16, 16, 32, 16, 16, 1, 16, 1};

sdpa_config_t* choose_config_xehpg(int head_size, int seq, bool thin_q, bool quantized, bool is_pa, bool is_prefill) {
    if (head_size <= 32) {
        if (seq <= 0 && is_pa) {
            return &xehpg_h32_pa;
        }
        if (quantized && seq >= 128) {
            if (thin_q) {
                return &xehpg_q_h32_2nd;
            }
            return &xehpg_q_h32;
        }
        if (thin_q) {
            return &xehpg_h32_2nd;
        }
        if (seq <= 32) {
            return &xehpg_h32_s32;
        }
        if (seq <= 64) {
            return &xehpg_h32_s64;
        }
        if (seq <= 256) {
            return &xehpg_h32_s256;
        }
        return &xehpg_h32;
    }
    if (head_size <= 64) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpg_h64 : &xehpg_h64_pa;
        }
        if (quantized) {
            if (thin_q) {
                if (seq <= 64) {
                    return &xehpg_q_h64_s64_2nd;
                }
                if (seq <= 128) {
                    return &xehpg_q_h64_s128_2nd;
                }
                return &xehpg_q_h64_2nd;
            }
            if (seq <= 32) {
                return &xehpg_q_h64_s32;
            }
            if (seq <= 64) {
                return &xehpg_q_h64_s64;
            }
            if (seq <= 128) {
                return &xehpg_q_h64_s128;
            }
            return &xehpg_q_h64;
        }
        if (thin_q) {
            return &xehpg_h64_2nd;
        }
        if (seq <= 64) {
            return &xehpg_h64_s64;
        }
        if (seq <= 128) {
            return &xehpg_h64_s128;
        }
        return &xehpg_h64;
    }
    if (head_size <= 128) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpg_h128 : &xehpg_h128_pa;
        }
        if (quantized) {
            if (thin_q) {
                // xehpg_q_h128_2nd (unroll_m_kq = 32) does not fit the Xe HPG register budget once K
                // is integer-typed: the KQ strategy is rejected, micro-kernel generation throws, and
                // SDPA silently falls back to sdpa_opt - which cannot index per-channel scales at
                // all. xehpg_h128_2nd differs only in unroll_m_kq (8) and does fit.
                if (seq <= 96 && seq > 1) {
                    return &xehpg_q_h128_s96_2nd;
                }
                return &xehpg_h128_2nd;
            }
            if (seq <= 64) {
                return &xehpg_q_h128_s64;
            }
            if (seq <= 512) {
                return &xehpg_q_h128_s512;
            }
            return &xehpg_q_h128;
        }
        if (thin_q) {
            if (seq <= 256) {
                return &xehpg_q_h128_2nd;
            }
            return &xehpg_h128_2nd;
        }
        if (seq <= 32) {
            return &xehpg_h128_s32;
        }
        return &xehpg_h128;
    }
    if (head_size <= 256) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpg_h256 : &xehpg_h256_pa;
        }
        if (thin_q) {
            if (quantized) {
                if (seq <= 96) {
                    return &xehpg_q_h256_s96_2nd;
                }
                return &xehpg_q_h256_2nd;
            }
            if (seq <= 32) {
                return &xehpg_h256_s32_2nd;
            }
            if (seq <= 64) {
                return &xehpg_h256_s64_2nd;
            }
            return &xehpg_h256_2nd;
        }
        if (quantized) {
            if (seq <= 64) {
                return &xehpg_q_h256_s64;
            }
            if (seq <= 512) {
                return &xehpg_q_h256_s512;
            }
            return &xehpg_q_h256;
        }
        if (seq <= 32) {
            return &xehpg_h256_s32;
        }
        if (seq <= 128) {
            return &xehpg_h256_s128;
        }
        return &xehpg_h256;
    }
    if (head_size <= 512) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpg_h512 : &xehpg_h512_pa;
        }
        if (quantized) {
            if (thin_q) {
                if (seq <= 64) {
                    return &xehpg_q_h512_s64_2nd;
                }
                if (seq <= 256) {
                    return &xehpg_q_h512_s256_2nd;
                }
                return &xehpg_q_h512_2nd;
            }
            if (seq <= 64) {
                return &xehpg_q_h512_s64;
            }
            if (seq <= 128) {
                return &xehpg_q_h512_s128;
            }
            if (seq <= 256) {
                return &xehpg_q_h512_s256;
            }
            return &xehpg_q_h512;
        }
        if (thin_q) {
            return &xehpg_h512_2nd;
        }
        return &xehpg_h512;
    }
    return nullptr;
}

sdpa_config_t* choose_config_xehpc(int head_size, int seq, bool thin_q, bool quantized, bool is_integrated, bool is_pa, bool is_prefill) {
    if (head_size <= 32) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpc_h32 : &xehpc_h32_pa;
        }
        if (thin_q) {
            return &xehpc_h32_2nd;
        }
        if (seq <= 32) {
            return &xehpc_h32_s32;
        }
        return &xehpc_h32;
    }
    if (head_size <= 64) {
        if (seq <= 0 && is_pa) {
            if (is_prefill) {
                return &xehpc_h64;
            }
            return thin_q ? &xehpc_h64_pa_2nd : &xehpc_h64_pa;
        }
        if (thin_q) {
            if (quantized) {
                if (seq <= 96) {
                    return &xehpc_q_h64_s96_2nd;
                }
                if (seq <= 256) {
                    return &xehpc_q_h64_s256_2nd;
                }
                if (seq <= 1152) {
                    return &xehpc_q_h64_s1152_2nd;
                }
                return &xehpc_q_h64_2nd;
            }

            if (seq <= 64) {
                return &xehpc_h64_s64_2nd;
            }
            return &xehpc_h64_2nd;
        }
        if (quantized) {
            if (seq <= 64) {
                return &xehpc_q_h64_s64;
            }
            if (seq <= 384) {
                return &xehpc_q_h64_s384;
            }
            if (seq <= 1024) {
                return &xehpc_q_h64_s1024;
            }
            return &xehpc_q_h64;
        }
        if (seq <= 32) {
            return &xehpc_h64_s32;
        }
        if (seq <= 64) {
            return &xehpc_h64_s64;
        }
        return &xehpc_h64;
    }
    if (head_size <= 128) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpc_h128 : &xehpc_h128_pa;
        }
        // On an integrated part a multi-token call whose key count is only known at run time is a
        // prefill over a long context; do not size it as if it had no keys.
        if (seq <= 0 && !thin_q && is_integrated) {
            seq = std::numeric_limits<int>::max();
        }
        if (quantized) {
            if (thin_q) {
                if (is_integrated) {
                    return &xehpc_q_h128_2nd_integrated;
                }
                if (seq <= 96) {
                    return &xehpc_q_h128_s96_2nd;
                }
                if (seq <= 512) {
                    return &xehpc_q_h128_s512_2nd;
                }
                return &xehpc_q_h128_2nd;
            }
            if (is_integrated) {
                if (seq <= 128) {
                    return &xehpc_q_h128_s128_integrated;
                }
            }
            if (seq <= 32) {
                return &xehpc_q_h128_s32;
            }
            if (seq <= 128) {
                return &xehpc_q_h128_s128;
            }
            return &xehpc_q_h128;
        }
        if (thin_q) {
            return is_integrated ? &xehpc_q_h128_2nd_integrated : &xehpc_h128_2nd;
        }
        if (seq <= 32) {
            return &xehpc_h128_s32;
        }
        if (seq <= 64) {
            return &xehpc_h128_s64;
        }
        return &xehpc_h128;
    }
    if (head_size <= 256) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpc_h256 : &xehpc_h256_pa;
        }
        if (thin_q) {
            return &xehpc_h256_2nd;
        }
        if (seq <= 64) {
            return &xehpc_h256_s64;
        }
        return &xehpc_h256;
    }
    if (head_size <= 512) {
        if (seq <= 0 && is_pa) {
            return is_prefill ? &xehpc_h512 : &xehpc_h512_pa;
        }
        if (thin_q) {
            if (quantized) {
                if (is_integrated) {
                    if (seq <= 64) {
                        return &xehpc_q_h512_s64_2nd_integrated;
                    }
                    if (seq <= 128) {
                        return &xehpc_q_h512_s128_2nd_integrated;
                    }
                    if (seq <= 256) {
                        return &xehpc_q_h512_s256_2nd_integrated;
                    }
                    if (seq <= 512) {
                        return &xehpc_q_h512_s512_2nd_integrated;
                    }
                    if (seq <= 1024) {
                        return &xehpc_q_h512_s1024_2nd_integrated;
                    }
                    return &xehpc_q_h512_2nd_integrated;
                }
                if (seq <= 512) {
                    return &xehpc_q_h512_s512_2nd;
                }
                if (seq <= 1024) {
                    return &xehpc_q_h512_s1024_2nd;
                }
                return &xehpc_q_h512_2nd;
            }

            if (is_integrated) {
                if (seq <= 256) {
                    return &xehpc_h512_s256_2nd_integrated;
                }
                if (seq <= 1024) {
                    return &xehpc_h512_s1024_2nd_integrated;
                }
                return &xehpc_h512_2nd_integrated;
            }
            if (seq <= 128) {
                return &xehpc_h512_s128_2nd;
            }
            if (seq <= 512) {
                return &xehpc_h512_s512_2nd;
            }
            if (seq <= 1024) {
                return &xehpc_h512_s1024_2nd;
            }
            return &xehpc_h512_2nd;
        }

        if (quantized) {
            if (is_integrated) {
                return &xehpc_q_h512_integrated;
            }
            if (seq <= 128) {
                return &xehpc_q_h512_s128;
            }
            return &xehpc_q_h512;
        }
        if (is_integrated) {
            if (seq <= 128) {
                return &xehpc_h512_s128_integrated;
            }
            return &xehpc_h512_integrated;
        }
        if (seq <= 64) {
            return &xehpc_h512_s64;
        }
        return &xehpc_h512;
    }
    return nullptr;
}

sdpa_config_t*
choose_config_xe2(int head_size, int seq, bool thin_q, bool quantized, bool is_integrated, bool is_pa, bool is_prefill, int v_head_size, gpu_arch arch) {
    if (is_pa && !is_prefill && !thin_q && (arch == gpu_arch::xe2 || arch == gpu_arch::xe3) && head_size > 128 && head_size <= 256 && v_head_size <= 256) {
        return &xe2_h256_pa_mixed;
    }
    if (seq <= 0 && is_pa) {
        return choose_config_xehpc(head_size, seq, thin_q, quantized, is_integrated, is_pa, is_prefill);
    }
    if (head_size <= 64) {
        if (quantized) {
            if (thin_q) {
                if (is_integrated) {
                    if (seq <= 96) {
                        return &xe2_q_h64_s96_2nd_integrated;
                    }
                    if (seq <= 384) {
                        return &xe2_q_h64_s384_2nd_integrated;
                    }
                    return &xe2_q_h64_2nd_integrated;
                }
                if (seq <= 64) {
                    return &xe2_q_h64_s64_2nd;
                }
                if (seq <= 128) {
                    return &xe2_q_h64_s128_2nd;
                }
                if (seq <= 384) {
                    return &xe2_q_h64_s384_2nd;
                }
                if (seq <= 512) {
                    return &xe2_q_h64_s512_2nd;
                }
                if (seq <= 768) {
                    return &xe2_q_h64_s768_2nd;
                }
                return &xe2_q_h64_2nd;
            }
            if (seq <= 32) {
                return &xe2_q_h64_s32;
            }
            if (is_integrated) {
                if (seq <= 128) {
                    return &xe2_q_h64_s128_integrated;
                }
            }
            if (seq <= 128) {
                return &xe2_q_h64_s128;
            }
            if (seq <= 384) {
                return &xe2_q_h64_s384;
            }
            if (seq <= 512) {
                return &xe2_q_h64_s512;
            }
            if (is_integrated) {
                if (seq <= 1024) {
                    return &xe2_q_h64_s1024_integrated;
                }
            }
            return &xe2_q_h64;
        }
    }

    if (head_size <= 128) {
        return choose_config_xehpc(head_size, seq, thin_q, quantized, is_integrated, is_pa, is_prefill);
    }

    if (head_size <= 256) {
        if (quantized) {
            if (is_integrated) {
                if (thin_q) {
                    if (seq < 384) {
                        return &xe2_q_h256_s384_2nd_integrated;
                    }
                    if (seq < 512) {
                        return &xe2_q_h256_s512_2nd_integrated;
                    }
                    if (seq < 768) {
                        return &xe2_q_h256_s768_2nd_integrated;
                    }
                    if (seq < 1152) {
                        return &xe2_q_h256_s1152_2nd_integrated;
                    }
                    return &xe2_q_h256_2nd_integrated;
                }
                if (seq <= 64) {
                    return &xe2_q_h256_s64_integrated;
                }
                if (seq <= 128) {
                    return &xe2_q_h256_s128_integrated;
                }
            }
            if (!thin_q) {
                if (seq <= 64) {
                    return &xe2_q_h256_s64;
                }
                if (seq <= 128) {
                    return &xe2_q_h256_s128;
                }
                if (seq <= 384) {
                    return &xe2_q_h256_s384;
                }
                return &xe2_q_h256;
            }
        }
    }
    return choose_config_xehpc(head_size, seq, thin_q, quantized, is_integrated, is_pa, is_prefill);
}

sdpa_config_t*
choose_config_xe3p(int head_size, int seq, bool thin_q, bool quantized, bool is_integrated, bool is_pa, bool is_prefill, int sliding_window, int v_head_size) {
    if (is_pa && !is_prefill && !thin_q) {
        if (head_size > 32 && head_size <= 64) {
            return &xe3_h64_pa;
        }
        if (head_size <= 32) {
            return &xe3_fma_h32_pa;
        }
        if (head_size <= 128) {
            return sliding_window == 0 ? &xe3_h128_pa_sw0 : &xe3_h128_pa;
        }
        if (head_size <= 256) {
            return &xe3_h256_pa;
        }
        if (head_size <= 512) {
            return &xe3_h512_pa;
        }
    }
    if (head_size <= 32) {
        if (thin_q) {
            return quantized ? &xe3_fma_q_h32_2nd : &xe3_fma_h64_2nd;
        }
        if (!quantized) {
            return &xe3_fma_h32;
        }
    }
    if (head_size <= 64) {
        if (thin_q) {
            return quantized ? &xe3_fma_q_h64_2nd : &xe3_fma_h64_2nd;
        }
        if (!quantized && !is_integrated) {
            return (seq > 0 && seq <= 2048) ? &xe3p_discrete_h64 : &xe3p_discrete_h64_pa;
        }
        return quantized ? &xe3_q_h64 : &xe3_h64;
    }
    if (head_size <= 96 && !thin_q && !quantized && !is_integrated) {
        return &xe3p_discrete_h96;
    }
    if (head_size <= 128) {
        if (thin_q) {
            return quantized ? &xe3_q_h128_2nd : &xe3_h128_2nd;
        }
        if (!quantized && !is_integrated) {
            return &xe3p_discrete_h128;
        }
        return quantized ? &xe3_q_h128 : &xe3_h128;
    }
    if (head_size <= 256) {
        if (thin_q) {
            return quantized ? &xe3_q_h256_2nd : &xe3_h256_2nd;
        }
        if (quantized) {
            return &xe3_q_h256;
        }
        if (!is_integrated) {
            return &xe3p_discrete_h256;
        }
        return choose_config_xe2(head_size, seq, thin_q, quantized, is_integrated, is_pa, is_prefill, v_head_size, gpu_arch::xe3p);
    }
    if (head_size <= 512) {
        if (thin_q) {
            if (quantized) {
                return &xe3_fma_f32_q_h512_2nd;
            }
            return &xe3_h512_2nd;
        }
        if (!quantized) {
            return &xe3_h512;
        }
        return &xe3_fma_q_h512;
    }
    return choose_config_xe2(head_size, seq, thin_q, quantized, is_integrated, is_pa, is_prefill, v_head_size, gpu_arch::xe3p);
}

}  // namespace

std::string SDPAMicroGenerator::get_build_options(const kernel_impl_params& params) const {
    auto base_options = KernelGenerator::get_build_options(params);
    std::string extra_options = " -Dcl_intel_dot_accumulate";
    extra_options += " -Dcl_intel_global_float_atomic";
    extra_options += " -Dcl_intel_subgroup_matrix_multiply_accumulate";
    extra_options += " -Dcl_intel_subgroup_split_matrix_multiply_accumulate";
    bool debug_pa_integrity_check = GPU_DEBUG_VALUE_OR(params.get_program().get_config().get_pa_integrity_check(), false);
    if (debug_pa_integrity_check && !m_is_gqa_single_token) {
        extra_options += " -DPA_INTEGRITY_CHECK=1";
    }

    return base_options + extra_options;
}

void SDPAMicroGenerator::init_sdpa_configuration(const kernel_impl_params& impl_param, sdpa_configuration& sdpa_config) {
    if (impl_param.is_type<scaled_dot_product_attention>()) {
        const auto& desc = impl_param.typed_desc<scaled_dot_product_attention>();
        auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
        auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
        auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);
        auto extended_output_transpose_order = extend_order_in_num_heads_dim(desc->output_transpose_order);

        sdpa_config = get_sdpa_configuration(impl_param, extended_input_q_transpose_order, extended_input_k_transpose_order, extended_input_v_transpose_order);
    } else {
        bool is_dynamic = impl_param.is_dynamic();
        const auto desc = impl_param.typed_desc<paged_attention>();
        sdpa_config.k_head_size = desc->k_head_size;
        sdpa_config.v_head_size = desc->v_head_size;
        sdpa_config.heads_num = desc->heads_num;
        sdpa_config.kv_heads_num = desc->kv_heads_num;
        sdpa_config.has_alibi_input = desc->has_alibi;
        sdpa_config.is_causal = true;
        sdpa_config.is_paged_attention = true;
        sdpa_config.paged_attention_block_size = static_cast<int64_t>(paged_attention::block_size);
        sdpa_config.paged_attention_sliding_window = desc->sliding_window;
        sdpa_config.has_score_aggregation = desc->has_score_aggregation;

        if (desc->scale_val.has_value()) {
            sdpa_config.has_const_scale_val = true;
            sdpa_config.scale_val = desc->scale_val.value();
        } else {
            sdpa_config.has_const_scale_val = false;
        }

        sdpa_config.has_score_aggregation = desc->has_score_aggregation;
        sdpa_config.has_rotated_blocks = desc->has_rotated_blocks;

        if (desc->heads_num != desc->kv_heads_num) {
            sdpa_config.broadcast_axis = 1;
            sdpa_config.kv_group_size = desc->heads_num / desc->kv_heads_num;
        }

        if (desc->has_scores_output() && !is_dynamic) {
            const auto& input_mem = impl_param.memory_deps;
            const auto max_context_len = input_mem.at(12);  // PagedAttentionInputIdx::MAX_CONTEXT_LEN
            mem_lock<int32_t, mem_lock_type::read> max_context_len_mem_lock(max_context_len, *impl_param.strm);
            sdpa_config.paged_attention_max_len = max_context_len_mem_lock[0];

            if (desc->has_score_aggregation) {
                const auto score_aggregation = input_mem.at(13);  // PagedAttentionInputIdx::SCORE_AGGREGATION
                mem_lock<int32_t, mem_lock_type::read> score_aggregation_mem_lock(score_aggregation, *impl_param.strm);

                auto total_tokens_num = 0;
                for (size_t i = 0; i < score_aggregation_mem_lock.size(); i++) {
                    total_tokens_num += score_aggregation_mem_lock[i];
                }
                sdpa_config.paged_attention_snap_kv_tokens = total_tokens_num;
            }
        }

        // If micro sdpa kernel is called by paged attention, then it is always used for prefill stage, and compressed QKV is not used.
        sdpa_config.is_kv_compressed = false;
        sdpa_config.use_asymmetric_quantization = false;

        // PagedAttentionInputIdx::ALIBI
        const auto has_alibi = impl_param.get_input_layout(11).count() > 0;
        const auto has_scale_input = !desc->scale_val.has_value();
        sdpa_config.input_num = 7;
        if (has_scale_input) {
            sdpa_config.input_num++;
        }

        if (has_alibi) {
            sdpa_config.input_num++;
        }
    }
}

KernelData SDPAMicroGenerator::get_kernel_data(const kernel_impl_params& params) const {
    std::vector<micro::Package> gemms(4);  // KQ, VS, KcQ and VcS
    sdpa_configuration sdpa_config;
    init_sdpa_configuration(params, sdpa_config);
    init_microkernels(params, sdpa_config, gemms[kq_id], gemms[vs_id], gemms[kcq_id], gemms[vcs_id], m_is_prefill, m_is_gqa_single_token);

    const auto& device_info = params.get_device_info();
    auto jit = get_jit_constants(params, gemms[kq_id], gemms[vs_id]);

    KernelData kd;
    kd.code = std::make_shared<KernelString>();
    kd.code->language = kernel_language::OCLC_V2;
    kd.code->entry_point = get_entry_point(params);
    kd.code->jit = "";
    kd.code->undefs = "";
    kd.code->options = get_build_options(params);
    kd.code->batch_compilation = false;
    kd.code->has_microkernels = true;
    kd.code->str = build_code(get_kernel_name(), jit, kd.code->entry_point);

    kd.params.arguments = get_arguments_desc(params);
    kd.update_dispatch_data_func = get_dispatch_data_func();

    kd.need_args_update = true;
    kd.need_dispatch_data_update = true;

    /* Generate microkernel shims */
    micro::ShimOptions shim_options;
    shim_options.subgroupSize = static_cast<int32_t>(get_subgroup_size(device_info.arch));
    shim_options.useTileOps = true;
    shim_options.decorator = "kq";

    kd.code->jit += micro::generate_shim(gemms[kq_id], micro::HostLanguage::OpenCL_C, shim_options);

    shim_options.microkernelID++;
    shim_options.decorator = "vs";
    kd.code->jit += micro::generate_shim(gemms[vs_id], micro::HostLanguage::OpenCL_C, shim_options);

    kd.micro_kernels.push_back(std::make_shared<micro::MicroKernelPackage>(gemms[kq_id]));
    kd.micro_kernels.push_back(std::make_shared<micro::MicroKernelPackage>(gemms[vs_id]));

    if (!m_is_prefill && !m_is_gqa_single_token) {
        shim_options.microkernelID++;
        shim_options.decorator = "kcq";
        kd.code->jit += micro::generate_shim(gemms[kcq_id], micro::HostLanguage::OpenCL_C, shim_options);

        shim_options.microkernelID++;
        shim_options.decorator = "vcs";
        kd.code->jit += micro::generate_shim(gemms[vcs_id], micro::HostLanguage::OpenCL_C, shim_options);

        kd.micro_kernels.push_back(std::make_shared<micro::MicroKernelPackage>(gemms[kcq_id]));
        kd.micro_kernels.push_back(std::make_shared<micro::MicroKernelPackage>(gemms[vcs_id]));
    }

    int max_grf_min = std::max(gemms[kq_id].grfMin, gemms[vs_id].grfMin);
    if (!m_is_prefill && !m_is_gqa_single_token) {
        max_grf_min = std::max(max_grf_min, std::max(gemms[kcq_id].grfMin, gemms[vcs_id].grfMin));
    }
    const int sg_per_wg = gemms[kq_id].getSetting("sg_per_wg_m") * gemms[kq_id].getSetting("sg_per_wg_n");
    const int kq_c_bytes = gemms[kq_id].getSetting("sg_tile_m") * gemms[kq_id].getSetting("sg_tile_n") * static_cast<int>(sizeof(float));
    const int vs_c_bytes = gemms[vs_id].getSetting("sg_tile_m") * gemms[vs_id].getSetting("sg_tile_n") * static_cast<int>(sizeof(float));
    const int softmax_bytes = 3 * gemms[kq_id].getSetting("sg_tile_n") * static_cast<int>(sizeof(float));
    const int est_total_grfs = max_grf_min + (kq_c_bytes + vs_c_bytes + softmax_bytes + 63) / 64;
    // On Xe3p, 512-GRF mode supports up to 16 SGs/XeCore (sg_per_wg <= 16).
    // Enable -cl-intel-512-GRF-per-thread when microkernel grfMin > 256 or combined ukernel + live host tiles > 248 GRFs.
    const bool is_discrete_xe3p = (device_info.arch >= gpu_arch::xe3p) && (device_info.dev_type == device_type::discrete_gpu);
    if (device_info.arch >= gpu_arch::xe3p && sg_per_wg <= 16 && (max_grf_min > 256 || (is_discrete_xe3p && est_total_grfs > 248))) {
        kd.code->options += " -cl-intel-512-GRF-per-thread";
    } else if (max_grf_min > 128 || (sg_per_wg <= 32 && is_discrete_xe3p && est_total_grfs > 128)) {
        kd.code->options += " -cl-intel-256-GRF-per-thread";
    }

    return kd;
}

// Use 'maybe_unused' to avoid DPC++ build error
[[maybe_unused]] const bool kq_common_scales = false;
[[maybe_unused]] const bool kq_common_zp = false;
[[maybe_unused]] const bool vs_common_scales = false;
[[maybe_unused]] const bool vs_common_zp = false;

// Per-channel key scales ([b, heads, 1, head_size]) vary along the KQ GEMM's *reduction* axis, so
// gemmstone has to broadcast them across the whole M extent. Describing that through 2D
// A-quantization is both fragile (the group descriptor has to cover every key tile) and expensive:
// with a zero point added on top, the register budget of the pinned KQ strategy is exceeded and
// micro-kernel generation fails outright, silently dropping SDPA onto sdpa_opt. Fold the scales
// into Q instead, which is exact and needs no quantization parameters in the GEMM at all:
//     sum_d K_int[m,d] * kscale[d] * Q[n,d] == sum_d K_int[m,d] * (kscale[d] * Q[n,d])
// K then becomes a plain int -> f16 upconvert; see FOLD_KEY_SCALES_INTO_Q in sdpa_micro.cl.
//
// For asymmetric quantization the key zero point is dropped along with the scale instead of being
// applied: -sum_d zp[d] * kscale[d] * Q[n,d] does not depend on the key m, so it shifts every logit
// of a query by the same constant, and softmax over the keys is invariant to such a shift (the
// attention scale and the mask preserve that). A sink logit, however, joins the softmax denominator
// unshifted, so with sinks the shift would survive - don't fold then.
inline bool micro_fold_key_scales_into_q(const kernel_impl_params& params, bool is_kv_compressed, bool use_asymmetric_quantization) {
    if (params.is_type<paged_attention>() || !is_kv_compressed || kq_common_scales) {
        return false;
    }
    if (use_asymmetric_quantization && params.typed_desc<scaled_dot_product_attention>()->has_sink_input) {
        return false;
    }
    // Per-channel scales have seq == 1 and one entry per channel; per-token scales have seq > 1.
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto scale_idx = get_data_inputs_num(*desc);
    const auto& ps = params.input_layouts[scale_idx].get_partial_shape();
    return ps[2].get_length() == 1 && ps[3].get_length() > 1;
}

// Per-channel value scales/zero points ([b, heads, 1, head_size]) are constant along the VS GEMM's
// *reduction* axis (the keys), so nothing forces them to be applied inside the k-loop. With
//     acc[d,n] = sum_t V_int[d,t] * S[t,n]     and     l[n] = sum_t S[t,n]
// (l is the softmax denominator the kernel already accumulates in SLM), the dequantized output is
//     out[d,n] = vscale[d] * (acc[d,n] / l[n] - vzp[d])
// exactly, for any number of k-chunks: both terms are linear in the chunk contributions, and the
// running-maximum correction rescales acc and l by the same per-query factor. Applying the scales
// once in the epilogue removes the per-element dequantization from the VS k-loop, the scale/zero
// point loads and prefetches, and gemmstone's ABOffset::Calc column-sum bookkeeping. It is also
// slightly more accurate: V enters the GEMM as an exactly representable integer instead of a
// dequantized value rounded to f16. See FOLD_VAL_SCALES_INTO_OUTPUT in sdpa_micro.cl.
inline bool micro_fold_value_scales_into_output(const kernel_impl_params& params, bool is_kv_compressed) {
    if (params.is_type<paged_attention>() || !is_kv_compressed || vs_common_scales || vs_common_zp) {
        return false;
    }
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto scale_idx = get_data_inputs_num(*desc) + 1;
    const auto& ps = params.input_layouts[scale_idx].get_partial_shape();
    return ps[2].get_length() == 1 && ps[3].get_length() > 1;
}

JitConstants SDPAMicroGenerator::get_jit_constants(const kernel_impl_params& params, const micro::Package& gemm_kq, const micro::Package& gemm_vs) const {
    auto jit = make_base_jit_constants(params);
    sdpa_configuration config;
    init_sdpa_configuration(params, config);

    if (config.is_paged_attention) {
        const auto desc = params.typed_desc<paged_attention>();
        const auto has_alibi = params.get_input_layout(paged_attention::PagedAttentionInputIdx::ALIBI).count() > 0;
        const auto has_scale_input = !desc->scale_val.has_value();
        const auto has_scores_output = desc->has_scores_output();
        const auto has_qq_bias = desc->has_qq_bias;

        const auto& in_offsets_map = params.in_port_to_shape_info_offset;
        const auto& out_offsets_map = params.out_port_to_shape_info_offset;
        constexpr static std::array input_ids = {paged_attention::PagedAttentionInputIdx::QUERY,
                                                 paged_attention::PagedAttentionInputIdx::KEY,
                                                 paged_attention::PagedAttentionInputIdx::VALUE,
                                                 paged_attention::PagedAttentionInputIdx::SUBSEQUENCE_BEGINS};
        for (size_t i = 0; i < input_ids.size(); i++) {
            const size_t tensor_id = input_ids[i];
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(i), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_scale_input) {
            const size_t tensor_id = paged_attention::PagedAttentionInputIdx::SCALE;
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(4), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }
        if (has_alibi) {
            const size_t tensor_id = paged_attention::PagedAttentionInputIdx::ALIBI;
            jit.add(make_layout_jit_constants("INPUT" + to_code_string(5), params.input_layouts[tensor_id], in_offsets_map.at(tensor_id)));
        }

        if (desc->has_sink_input) {
            const auto& sink_layout = params.input_layouts[PagedAttentionInputIdx::SINKS];
            jit.make("SINK_DATA_T", to_ocl_type(sink_layout.data_type));
            jit.make("HAS_SINK_INPUT", 1);
        }

        if (has_qq_bias && !m_is_prefill) {
            jit.make("HAS_QQ_BIAS", 1);
            const auto& qq_bias_layout = params.input_layouts[paged_attention::PagedAttentionInputIdx::QQ_BIAS];
            jit.make("QQ_BIAS_DATA_T", to_ocl_type(qq_bias_layout.data_type));
            const auto& qq_bias_begins_layout = params.input_layouts[paged_attention::PagedAttentionInputIdx::QQ_BIAS_BEGINS];
            jit.make("QQ_BIAS_BEGINS_DATA_T", to_ocl_type(qq_bias_begins_layout.data_type));
        }

        jit.add(make_layout_jit_constants("OUTPUT", params.output_layouts[0], out_offsets_map.at(0)));
        if (has_scores_output) {
            jit.add(make_layout_jit_constants("OUTPUT" + to_code_string(1), params.output_layouts[1], out_offsets_map.at(1)));
        }
        jit.make("SLIDING_WINDOW_SIZE", desc->sliding_window);
    } else {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        jit.add(make_tensors_jit_constants(params));
        if (desc->has_sink_input) {
            const auto& sink_layout = params.input_layouts[ScaledDotProductAttentionInputIdx::SINK];
            jit.make("SINK_DATA_T", to_ocl_type(sink_layout.data_type));
            jit.make("HAS_SINK_INPUT", 1);
        }

        // QQ_BIAS is a paged-attention-only feature.
        jit.make("HAS_QQ_BIAS", 0);

        jit.make("SLIDING_WINDOW_SIZE", config.sliding_window);
    }
    const auto& device_info = params.get_device_info();

    const auto& Q = params.input_layouts[0];
    const auto& K = (config.is_paged_attention && !m_is_prefill) ? params.input_layouts[3] : params.input_layouts[1];
    const auto& V = (config.is_paged_attention && !m_is_prefill) ? params.input_layouts[4] : params.input_layouts[2];
    const auto& out = params.output_layouts[0];
    const auto& out_ps = out.get_partial_shape();

    const auto head_size = micro_get_head_size(params, 0);
    const auto k_head_size = micro_get_head_size(params, 1);
    const auto v_head_size = micro_get_head_size(params, 2);

    const auto d_max = get_d_max(k_head_size);
    const auto head_num = micro_get_num_heads(params, 0);
    const auto batch = out_ps[0] * static_cast<ov::Dimension>(head_num);

    auto ldq = k_head_size * ov::element::Type(Q.data_type).size();
    auto ldk = k_head_size * ov::element::Type(K.data_type).size();
    auto ldv = v_head_size * ov::element::Type(V.data_type).size();
    auto lda = v_head_size * ov::element::Type(out.data_type).size();

    jit.make("D_MAX", d_max);
    jit.make("SUBGROUP_SIZE", get_subgroup_size(device_info.arch));
    jit.make("INVERT_SCALE", false);
    jit.make("SCALE_DATA_T", "half");
    jit.make("HEAD_SIZE", k_head_size);

    auto data_inputs_num = micro_get_input_num(params, config);

    size_t scale_input_idx = 4;
    jit.make("IS_CAUSAL", config.is_causal);
    jit.make("CAUSAL_MASK_LOWER_RIGHT", config.causal_lower_right);
    if (!config.is_paged_attention) {
        const bool has_attn_mask_input = sdpa_has_runtime_attn_mask_input(params);
        if (config.has_const_attn_mask_val) {
            jit.make("WITH_ATTN_MASK", 0);
            jit.make("STATIC_SCALAR_ATTN_MASK_VALUE", config.attn_mask_val);
            // scale_input_idx -= 1;
        } else {
            jit.make("WITH_ATTN_MASK", has_attn_mask_input ? 1 : 0);
        }
    } else {
        jit.make("WITH_ATTN_MASK", 0);
        jit.make("PAGED_ATTENTION_BLOCK_SIZE", config.paged_attention_block_size);
        const auto desc = params.typed_desc<paged_attention>();
        if (desc->has_token_type_ids) {
            jit.make("HAS_TOKEN_TYPE_IDS", 1);
            // the kernel checks the runtime size: an empty token_type_ids input disables the bidirectional masking
            const size_t tensor_id = PagedAttentionInputIdx::TOKEN_TYPE_IDS;
            jit.add(make_layout_jit_constants("TOKEN_TYPE_IDS", params.input_layouts[tensor_id], params.in_port_to_shape_info_offset.at(tensor_id)));
            if (pa_micro_uses_tt_bounds(*desc)) {
                jit.make("USE_TT_BOUNDS", 1);  // group bounds precomputed by the pa_tt_bounds stage
            }
        }
    }

    if (config.has_const_scale_val) {
        jit.make("STATIC_SCALE_VALUE", config.scale_val);
        jit.make("STATIC_SCALE_VALUE_INV", 1.0F / config.scale_val);
    } else {
        jit.make("WITH_SCALE", data_inputs_num > scale_input_idx);
    }

    jit.make("Q_ALIGN", micro::alignment_for_ld(static_cast<int>(ldq)));
    jit.make("K_ALIGN", micro::alignment_for_ld(static_cast<int>(ldk)));
    jit.make("V_ALIGN", micro::alignment_for_ld(static_cast<int>(ldv)));
    jit.make("A_ALIGN", micro::alignment_for_ld(static_cast<int>(lda)));

    jit.make("IS_PREFILL", m_is_prefill);
    jit.make("IS_GQA_SINGLE_TOKEN", m_is_gqa_single_token);
    jit.make("TRANSPOSE_K", false);
    jit.make("TRANSPOSE_V", micro_is_v_transposed(params));
    jit.make("IS_PAGED_ATTENTION", config.is_paged_attention ? 1 : 0);
    jit.make("KV_HEADS_NUM", config.kv_heads_num);
    jit.make("HEADS_NUM", m_is_gqa_single_token ? config.kv_heads_num : config.heads_num);

    jit.make("QRY_DATA_T", to_ocl_type(Q.data_type));
    jit.make("KEY_DATA_T", to_ocl_type(K.data_type));
    jit.make("VAL_DATA_T", to_ocl_type(V.data_type));

    auto elems_per_byte = [](ov::element::Type dt) {
        switch (dt) {
        case ov::element::u4:
        case ov::element::i4:
            return 2;
        default:
            return 1;
        }
    };

    const bool use_asymmetric_quantization = config.use_asymmetric_quantization;
    if (!config.is_paged_attention && config.is_kv_compressed) {
        const auto& key_cache_comp_scale = params.input_layouts[data_inputs_num];
        const auto& value_cache_comp_scale = params.input_layouts[data_inputs_num + 1];
        jit.make("KV_COMPRESSED", 1);
        jit.make("KEY_ATTR_SCALES_DATA_T", to_ocl_type(key_cache_comp_scale.data_type));
        jit.make("VAL_ATTR_SCALES_DATA_T", to_ocl_type(value_cache_comp_scale.data_type));

        int kq_scale_mask = (static_cast<int>(config.is_kv_compressed) << 1) | static_cast<int>(kq_common_scales);
        int vs_scale_mask = (static_cast<int>(config.is_kv_compressed) << 1) | static_cast<int>(vs_common_scales);
        jit.make("KEY_SCALES", kq_scale_mask);
        jit.make("VAL_SCALES", vs_scale_mask);

        // Derive group size from the scale tensor shape.
        // Scale shape is [batch, heads, seq, num_groups], where num_groups = head_size / group_size.
        // If seq == 1, the scale is broadcast across all tokens (per-channel quantization).
        const auto key_scale_seq = key_cache_comp_scale.get_partial_shape()[2].get_length();
        const auto key_scale_groups = key_cache_comp_scale.get_partial_shape()[3].get_length();
        const auto key_group_size = head_size / key_scale_groups;
        const auto val_scale_seq = value_cache_comp_scale.get_partial_shape()[2].get_length();
        const auto val_scale_groups = value_cache_comp_scale.get_partial_shape()[3].get_length();
        const auto val_group_size = head_size / val_scale_groups;
        jit.make("KEY_GROUP_SIZE", key_group_size);
        jit.make("VAL_GROUP_SIZE", val_group_size);
        const bool is_key_by_channel = (key_scale_seq == 1 && key_scale_groups > 1);
        const bool is_value_by_channel = (val_scale_seq == 1 && val_scale_groups > 1);
        if (is_key_by_channel) {
            jit.make("IS_KEY_BY_CHANNEL", 1);
        }
        if (is_value_by_channel) {
            jit.make("IS_VALUE_BY_CHANNEL", 1);
        }
        // Per-channel key scales are folded into Q rather than applied to K in the KQ micro-kernel,
        // and the key zero point is dropped with them; see micro_fold_key_scales_into_q().
        if (is_key_by_channel && micro_fold_key_scales_into_q(params, config.is_kv_compressed, use_asymmetric_quantization)) {
            jit.make("FOLD_KEY_SCALES_INTO_Q", 1);
        }
        // Per-channel value scales/zero points are applied once in the epilogue rather than to every
        // V element inside the VS k-loop; see micro_fold_value_scales_into_output().
        if (is_value_by_channel && micro_fold_value_scales_into_output(params, config.is_kv_compressed)) {
            jit.make("FOLD_VAL_SCALES_INTO_OUTPUT", 1);
        }

        jit.add(make_layout_jit_constants("KEY_SCALE", key_cache_comp_scale, params.in_port_to_shape_info_offset.at(data_inputs_num)));
        jit.add(make_layout_jit_constants("VAL_SCALE", value_cache_comp_scale, params.in_port_to_shape_info_offset.at(data_inputs_num + 1)));

        const std::vector<int64_t> default_order = {0, 1, 2, 3};
        jit.add(convert_strides("KEY_COMP", "KEY_SCALE", default_order));
        jit.add(convert_strides("VAL_COMP", "VAL_SCALE", default_order));

        jit.add(unit_parameters("KEY_COMP"));
        jit.add(unit_parameters("VAL_COMP"));

        if (use_asymmetric_quantization) {
            const auto& key_cache_comp_zp = params.input_layouts[data_inputs_num + 2];
            const auto& value_cache_comp_zp = params.input_layouts[data_inputs_num + 3];
            jit.make("KEY_ATTR_ZP_DATA_T", to_ocl_type(key_cache_comp_zp.data_type));
            jit.make("VAL_ATTR_ZP_DATA_T", to_ocl_type(value_cache_comp_zp.data_type));

            int kq_zp_mask = (static_cast<int>(use_asymmetric_quantization) << 1) | static_cast<int>(kq_common_zp);
            int vs_zp_mask = (static_cast<int>(use_asymmetric_quantization) << 1) | static_cast<int>(vs_common_zp);
            jit.make("KEY_ZERO_POINTS", kq_zp_mask);
            jit.make("VAL_ZERO_POINTS", vs_zp_mask);
            jit.make("KEY_ZP_ELEMENTS_PER_BYTE", elems_per_byte(key_cache_comp_zp.data_type));
            jit.make("VAL_ZP_ELEMENTS_PER_BYTE", elems_per_byte(value_cache_comp_zp.data_type));
        }
    }

    if (config.is_paged_attention && data_type_traits::is_i8_u8(K.data_type)) {
        auto pa_desc = params.typed_desc<paged_attention>();
        jit.make("IS_KV_COMPRESSED_PA", true);

        const auto kv_precision = params.get_program().get_config().get_kv_cache_precision();
        const bool is_int4_logical = data_type_traits::is_i4_u4(kv_precision);

        auto scales_zp_size = 4;  // scale + zp
        if (is_int4_logical) {
            // INT4 KV cache with BY_CHANNEL K quantization:
            // K: dim order {0,1,3,2} (col-major), packed block_size in innermost dim
            //    physical: [blocks, heads, head_size, packed_block + scales] u8
            //    packed_block = block_size/2 bytes, scales = 4 bytes
            // V: dim order {0,1,2,3} (row-major), packed head_size in innermost dim
            //    physical: [blocks, heads, block_size, packed_head + scales] u8
            jit.make("IS_INT4_KV_CACHE", 1);
            jit.make("IS_KEY_BY_CHANNEL", 1);
            jit.make("ADJUSTED_K_HEAD_SIZE", k_head_size);
            jit.make("ADJUSTED_V_HEAD_SIZE", v_head_size / 2 + scales_zp_size);
            jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", config.paged_attention_block_size / 2 + scales_zp_size);
        } else if (pa_desc->is_key_by_channel) {
            jit.make("IS_KEY_BY_CHANNEL", 1);
            jit.make("ADJUSTED_K_HEAD_SIZE", k_head_size);
            jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", config.paged_attention_block_size + scales_zp_size);
            jit.make("ADJUSTED_V_HEAD_SIZE", v_head_size + scales_zp_size);
        } else {
            jit.make("ADJUSTED_K_HEAD_SIZE", k_head_size + scales_zp_size);
            jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", config.paged_attention_block_size);
            jit.make("ADJUSTED_V_HEAD_SIZE", v_head_size + scales_zp_size);
        }
    } else if (config.is_paged_attention) {
        jit.make("ADJUSTED_K_HEAD_SIZE", k_head_size);
        jit.make("ADJUSTED_V_HEAD_SIZE", v_head_size);
        jit.make("ADJUSTED_PAGED_ATTENTION_BLOCK_SIZE", config.paged_attention_block_size);
    }

    const auto compressed_dt = !config.is_paged_attention && config.is_kv_compressed
                                   ? params.typed_desc<scaled_dot_product_attention>()->quantization_attributes.quantization_dt
                                   : ov::element::dynamic;
    const bool is_byte_packed_int4 = !config.is_paged_attention && data_type_traits::is_i4_u4(compressed_dt);
    if (is_byte_packed_int4) {
        jit.make("IS_INT4_KV_CACHE", 1);
    }
    jit.make("KEY_ELEMENTS_PER_BYTE", elems_per_byte(compressed_dt.is_dynamic() ? ov::element::Type(K.data_type) : ov::element::Type(compressed_dt)));
    jit.make("VAL_ELEMENTS_PER_BYTE", elems_per_byte(compressed_dt.is_dynamic() ? ov::element::Type(V.data_type) : ov::element::Type(compressed_dt)));

    int tile_k = gemm_kq.getSetting("wg_tile_m");
    int tile_q = gemm_kq.getSetting("wg_tile_n");
    int tile_v = gemm_vs.getSetting("wg_tile_m");

    const ov::Dimension n_keys = micro_get_seq_length(params, 1);
    const ov::Dimension n_queries = micro_get_seq_length(params, 0);
    const ov::Dimension n_values = ov::Dimension(ov::util::narrow_cast<ov::Dimension::value_type>(v_head_size));

    bool d_full = (head_size == static_cast<size_t>(d_max));
    bool v_full = (head_size == static_cast<size_t>(tile_v));
    jit.make("V_FULL", v_full ? 1 : 0);
    bool k_full = !n_keys.is_dynamic() && (n_keys.get_length() % tile_k) == 0;
    bool q_full = !n_queries.is_dynamic() && (n_queries.get_length() % tile_q) == 0;

    auto Q_num_heads_dim = micro_get_num_heads(params, 0);
    auto K_num_heads_dim = micro_get_num_heads(params, 1);

    const bool may_have_mixed_k_boundary = config.is_paged_attention && !m_is_prefill && !m_is_gqa_single_token;
    jit.make("REMAINDER_K", !k_full || may_have_mixed_k_boundary);
    jit.make("KV_GROUP_SIZE", Q_num_heads_dim / K_num_heads_dim);

    if (d_full) {
        const auto sg_size = get_subgroup_size(device_info.arch);
        constexpr size_t packed_elems_per_uint = sizeof(uint32_t) / sizeof(ov::float16);
        constexpr size_t max_block_elems = 16;  // max 16 elements per block load/store per item
        const auto q_block_elems = (d_max / packed_elems_per_uint) / sg_size;
        if (ldq % 4 == 0 && q_block_elems <= max_block_elems) {
            jit.make("BLOCK_Q", 1);
        }
        // TODO: Causes accuracy drop for static SD model. Enable back once the issue is resolved
        // const auto a_block_elems = static_cast<size_t>(gemm_vs.getSetting("sg_tile_m")) / sg_size;
        // if (lda % 4 == 0 && v_full && a_block_elems <= max_block_elems)
        //     jit.make("BLOCK_A", 1);
        jit.make("REMAINDER_Q", !q_full);
    } else if (device_info.arch >= gpu_arch::xe_hpc) {
        const auto sg_size = get_subgroup_size(device_info.arch);
        const auto q_elem_size = ov::element::Type(Q.data_type).size();
        constexpr size_t packed_elems_per_uint = sizeof(uint32_t) / sizeof(ov::float16);
        constexpr size_t max_block_elems = 16;
        const auto q_full_block_elems = (d_max / packed_elems_per_uint) / sg_size;
        bool q_pad_aligned = !Q.data_padding.is_dynamic();
        if (config.is_paged_attention) {
            const size_t pa_ldq_elems = (m_is_gqa_single_token ? k_head_size : (k_head_size * static_cast<size_t>(config.heads_num))) +
                                        static_cast<size_t>(Q.data_padding._lower_size[1] + Q.data_padding._upper_size[1]);
            q_pad_aligned = q_pad_aligned && (pa_ldq_elems * q_elem_size) % 16 == 0 &&
                            (static_cast<size_t>(Q.data_padding._lower_size[1]) * q_elem_size) % 16 == 0 && Q.data_padding._lower_size[0] == 0 &&
                            Q.data_padding._lower_size[2] == 0 && Q.data_padding._upper_size[2] == 0 && Q.data_padding._lower_size[3] == 0 &&
                            Q.data_padding._upper_size[3] == 0;
        } else {
            q_pad_aligned = q_pad_aligned && !Q.data_padding;
        }
        if (q_elem_size == sizeof(ov::float16) && ldq % 16 == 0 && (head_size % (packed_elems_per_uint * sg_size)) == 0 &&
            q_full_block_elems <= max_block_elems && q_pad_aligned) {
            const auto q_valid_block_elems = (head_size / packed_elems_per_uint) / sg_size;
            if (q_valid_block_elems > 0 && q_valid_block_elems < q_full_block_elems) {
                jit.make("BLOCK_Q_PARTIAL_UINTS", q_valid_block_elems);
                jit.make("REMAINDER_Q", !q_full);
            }
        }
    }

    if (device_info.arch >= gpu_arch::xe_hpc) {
        const auto out_elem_size = ov::element::Type(out.data_type).size();
        const auto vbytes = static_cast<size_t>(n_values.get_length()) * out_elem_size;
        const auto sg_tile_m = static_cast<size_t>(gemm_vs.getSetting("sg_tile_m"));
        const auto sg_tile_n = static_cast<size_t>(gemm_vs.getSetting("sg_tile_n"));
        const auto sg_size = get_subgroup_size(device_info.arch);
        size_t lda_bytes = 0;
        bool lda_known = false;
        if (!out.data_padding && !out.data_padding.is_dynamic()) {
            if (config.is_paged_attention) {
                const size_t lda_elems = m_is_gqa_single_token ? v_head_size : (v_head_size * static_cast<size_t>(config.heads_num));
                lda_bytes = lda_elems * out_elem_size;
                lda_known = true;
            } else {
                const auto ext_out_order = extend_order_in_num_heads_dim(params.typed_desc<scaled_dot_product_attention>()->output_transpose_order);
                if (ext_out_order[3] == 3) {
                    if (ext_out_order[2] == 2) {
                        lda_bytes = v_head_size * out_elem_size;
                        lda_known = true;
                    } else if (ext_out_order[2] == 1) {
                        lda_bytes = static_cast<size_t>(head_num) * v_head_size * out_elem_size;
                        lda_known = true;
                    }
                }
            }
        }
        // tile_ops.cl defines DEF_BLOCK2D_LOAD_STORE for half/bf16 with SG=16, BR in {16, 32}, BC=8.
        const bool block2d_compatible =
            out_elem_size == sizeof(ov::float16) && sg_size == 16 && (sg_tile_m == 16 || sg_tile_m == 32) && sg_tile_n >= 8 && (sg_tile_n % 8) == 0;
        const bool use_block2d =
            lda_known && lda_bytes >= 64 && lda_bytes <= 262144 && (lda_bytes % 16) == 0 && vbytes >= 64 && (vbytes % 4) == 0 && block2d_compatible;
        GPU_DEBUG_TRACE_DETAIL << "BLOCK_2D_A check: sg_tile_m=" << sg_tile_m << " sg_tile_n=" << sg_tile_n << " sg_size=" << sg_size
                               << " lda_bytes=" << lda_bytes << " vbytes=" << vbytes << " block2d_compatible=" << block2d_compatible << " => "
                               << (use_block2d ? "enabled" : "disabled") << std::endl;
        if (use_block2d) {
            jit.make("BLOCK_2D_A", 1);
        }
    }

    if (device_info.arch >= gpu_arch::xe_hpc) {
        const int disabled_prefetch = GPU_DEBUG_VALUE_OR(params.get_program().get_config().get_micro_sdpa_disable_prefetch(), 0);
        if (!(disabled_prefetch & 1)) {
            jit.make("PREFETCH_MASK", 1);
        }
        const bool enable_kv_prefetch = (!config.is_paged_attention || m_is_prefill) && !is_byte_packed_int4;
        const bool enable_k_prefetch = enable_kv_prefetch && ((disabled_prefetch & 2) == 0);
        jit.make("PREFETCH_K0", enable_k_prefetch);
        jit.make("PREFETCH_K", enable_k_prefetch);
        jit.make("PREFETCH_V", enable_kv_prefetch && ((disabled_prefetch & 4) == 0));
        bool no_rem = d_full && v_full && k_full;
        jit.make("PREFETCH_REMAINDER", !no_rem);
        jit.make("PREFETCH_D_MAX", std::min<int64_t>(d_max, 64));
    }

    auto convert_strides = [](std::string target_prefix, std::string source_prefix, const std::vector<int64_t> order) {
        JitConstants definitions({});

        std::vector<std::string> target_stride_definitions = {
            target_prefix + "_S0",
            target_prefix + "_S1",
            target_prefix + "_S2",
            target_prefix + "_S3",
        };

        std::vector<std::string> source_stride_definitions = {
            source_prefix + "_BATCH_PITCH",
            source_prefix + "_FEATURE_PITCH",
            source_prefix + "_Y_PITCH",
            source_prefix + "_X_PITCH",
        };

        std::vector<std::string> target_size_definitions = {
            target_prefix + "_D0",
            target_prefix + "_D1",
            target_prefix + "_D2",
            target_prefix + "_D3",
        };

        std::vector<std::string> source_size_definitions = {
            source_prefix + "_BATCH_NUM",
            source_prefix + "_FEATURE_NUM",
            source_prefix + "_SIZE_Y",
            source_prefix + "_SIZE_X",
        };

        for (size_t i = 0; i < target_stride_definitions.size(); i++) {
            definitions.make(target_stride_definitions[i], source_stride_definitions[order[i]]);
            definitions.make(target_size_definitions[i], source_size_definitions[order[i]]);
        }

        return definitions;
    };

    if (config.is_paged_attention) {
        const std::vector<int64_t> default_order = {0, 1, 2, 3};
        jit.add(convert_strides("QRY", "INPUT0", default_order));
        jit.add(convert_strides("KEY", "INPUT1", default_order));
        jit.add(convert_strides("VAL", "INPUT2", default_order));
        jit.add(convert_strides("DST", "OUTPUT", default_order));

    } else {
        auto desc = params.typed_desc<scaled_dot_product_attention>();
        auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
        auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
        auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);
        auto extended_output_transpose_order = extend_order_in_num_heads_dim(desc->output_transpose_order);
        jit.add(convert_strides("QRY", "INPUT0", extended_input_q_transpose_order));
        jit.add(convert_strides("KEY", "INPUT1", extended_input_k_transpose_order));
        jit.add(convert_strides("VAL", "INPUT2", extended_input_v_transpose_order));
        jit.add(convert_strides("DST", "OUTPUT", extended_output_transpose_order));

        // Q/K/V batch may be broadcast (each is 1 or equal). An input whose batch differs from the
        // output batch, or is dynamic, needs a modulo on its batch index in the kernel.
        const auto q_batch = get_batch_size(params.get_input_layout(0), extended_input_q_transpose_order);
        const auto k_batch = get_batch_size(params.get_input_layout(1), extended_input_k_transpose_order);
        const auto v_batch = get_batch_size(params.get_input_layout(2), extended_input_v_transpose_order);
        // -1 means dynamic
        const auto out_batch = get_broadcast_batch(q_batch, k_batch, v_batch);
        jit.make("BROADCAST_Q_BATCH", (out_batch == -1) || (q_batch != out_batch) ? 1 : 0);
        jit.make("BROADCAST_K_BATCH", (out_batch == -1) || (k_batch != out_batch) ? 1 : 0);
        jit.make("BROADCAST_V_BATCH", (out_batch == -1) || (v_batch != out_batch) ? 1 : 0);
    }

    jit.add(unit_parameters("QRY"));
    jit.add(unit_parameters("KEY"));
    jit.add(unit_parameters("VAL"));
    jit.add(unit_parameters("DST"));

    if (data_inputs_num > 3 && !config.is_paged_attention && sdpa_has_runtime_attn_mask_input(params)) {
        jit.add(convert_strides("MSK", "INPUT3", {0, 1, 2, 3}));
        jit.add(unit_parameters("MSK"));
    }

    // std::cout << "JIT for micro kernel:" << std::endl;
    // for (auto it : jit) {
    //     std::cout << "jit[" << it.name << "] = " << it.value << std::endl;
    // }
    // std::cout << std::endl;

    return jit;
}

Arguments SDPAMicroGenerator::get_arguments_desc(const kernel_impl_params& params) const {
    Arguments args;
    sdpa_configuration config;
    init_sdpa_configuration(params, config);
    if (params.is_dynamic()) {
        args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
    }

    auto data_inputs_num = micro_get_input_num(params, config);

    if (config.is_paged_attention) {
        const auto desc = params.typed_desc<paged_attention>();
        const auto has_qq_bias = desc->has_qq_bias;
        if (m_is_prefill) {
            args.push_back({ArgumentDescriptor::Types::INPUT, 1});  // Key
            args.push_back({ArgumentDescriptor::Types::INPUT, 0});  // Q
            args.push_back({ArgumentDescriptor::Types::INPUT, 2});  // Value
        } else {
            args.push_back({ArgumentDescriptor::Types::INPUT, 3});  // Key cache
            args.push_back({ArgumentDescriptor::Types::INPUT, 0});  // Q
            args.push_back({ArgumentDescriptor::Types::INPUT, 4});  // Value cache
            args.push_back({ArgumentDescriptor::Types::INPUT, 1});  // Key
            args.push_back({ArgumentDescriptor::Types::INPUT, 2});  // Value
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});  // A

        args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SUBSEQUENCE_BEGINS});  // subsequence_begins
        if (!m_is_prefill) {
            args.push_back({ArgumentDescriptor::Types::INPUT, 5});  // past_lens
            args.push_back({ArgumentDescriptor::Types::INPUT, 7});  // block_indices
            args.push_back({ArgumentDescriptor::Types::INPUT, 8});  // block_indices_begins
        }
        if (!config.has_const_scale_val) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SCALE});  // scale
        }

        if (desc->has_sink_input) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::SINKS});  // sink
        }

        if (has_qq_bias && !m_is_prefill) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QQ_BIAS});  // qq_bias
            args.push_back(
                {ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::QQ_BIAS_BEGINS});  // qq_bias_begins                              // qq_bias_num
        }

        if (desc->has_token_type_ids) {
            args.push_back({ArgumentDescriptor::Types::INPUT, PagedAttentionInputIdx::TOKEN_TYPE_IDS});  // token_type_ids
        }

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3});  // blocked_indexes_start_and_gws_mapping
        if (pa_micro_uses_tt_bounds(*desc)) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 4});  // tt_bounds
        }
    } else {
        args.push_back({ArgumentDescriptor::Types::INPUT, ScaledDotProductAttentionInputIdx::KEY});    // K
        args.push_back({ArgumentDescriptor::Types::INPUT, ScaledDotProductAttentionInputIdx::QUERY});  // Q
        args.push_back({ArgumentDescriptor::Types::INPUT, ScaledDotProductAttentionInputIdx::VALUE});  // V
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});                                        // A

        const uint32_t attn_mask_idx = ScaledDotProductAttentionInputIdx::ATTN_MASK;
        if (sdpa_has_runtime_attn_mask_input(params)) {
            args.push_back({ArgumentDescriptor::Types::INPUT, attn_mask_idx});  // mask
        }
        const uint32_t scale_idx = ScaledDotProductAttentionInputIdx::SCALE;
        if (config.input_num > scale_idx && !config.has_const_scale_val) {
            args.push_back({ArgumentDescriptor::Types::INPUT, scale_idx});  // Scale
        }
        const uint32_t sink_idx = ScaledDotProductAttentionInputIdx::SINK;
        if (config.input_num > sink_idx) {
            args.push_back({ArgumentDescriptor::Types::INPUT, sink_idx});  // Sink
        }

        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});  // D
        args.push_back({ArgumentDescriptor::Types::SCALAR, 1});  // K
        args.push_back({ArgumentDescriptor::Types::SCALAR, 2});  // Q
    }

    if (config.is_kv_compressed) {
        const bool is_asym_quantization = config.use_asymmetric_quantization;
        uint32_t input_idx = static_cast<uint32_t>(data_inputs_num);
        args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 0});  // K scales
        if (is_asym_quantization) {
            args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 2});  // K zp
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 1});  // V scales
        if (is_asym_quantization) {
            args.push_back({ArgumentDescriptor::Types::INPUT, input_idx + 3});  // V zp
        }
    }

    return args;
}

DispatchDataFunc SDPAMicroGenerator::get_dispatch_data_func() const {
    return DispatchDataFunc{[](const RuntimeParams& impl_param, KernelData& kd, ImplRuntimeParams* rt_params) {
        auto& wgs = kd.params.workGroups;
        auto& scalars = kd.params.scalars;
        scalars.clear();
        scalars.reserve(3);

        auto params = impl_param;
        if (!params.is_dynamic()) {
            const auto& device_info = params.get_device_info();
            const auto& gemms = kd.micro_kernels;
            const auto& gemm_kq = gemms[kq_id]->p;

            const auto& out = params.output_layouts[0];
            const auto& out_ps = out.get_partial_shape();

            const auto v_head_size = micro_get_head_size(params, 2);
            auto head_num = micro_get_num_heads(params, 0);

            if (params.is_type<paged_attention>()) {
                auto* pa_rt_params = static_cast<PagedAttentionRuntimeParams*>(rt_params);
                if (pa_rt_params->stage == PagedAttentionStage::GENERATE) {
                    head_num = micro_get_num_heads(params, 1);
                }
            }

            auto wg_tile_q = gemm_kq.getSetting("wg_tile_n");
            auto sg_per_wg = gemm_kq.getSetting("sg_per_wg_m") * gemm_kq.getSetting("sg_per_wg_n");

            const ov::Dimension n_keys = micro_get_aligned_seq_length(params, 1, wg_tile_q);
            const ov::Dimension n_queries = micro_get_aligned_seq_length(params, 0, wg_tile_q);

            wgs.local = {get_subgroup_size(device_info.arch), (size_t)sg_per_wg, 1};
            wgs.global = wgs.local;

            wgs.global[0] *= ceil_div(n_queries.get_length(), wg_tile_q);
            if (params.is_type<paged_attention>()) {
                wgs.global[1] *= head_num;
                wgs.global[2] *= 1;
            } else {
                wgs.global[1] *= head_num;
                wgs.global[2] *= out_ps[0].get_length();
            }

            auto to_int32 = [](size_t value) {
                OPENVINO_ASSERT(value <= static_cast<size_t>(std::numeric_limits<int32_t>::max()), "[GPU] SDPA micro scalar value exceeds int32 range");
                return static_cast<int32_t>(value);
            };

            ScalarDescriptor s_d{ScalarDescriptor::Types::INT32};
            s_d.v.s32 = to_int32(v_head_size);
            scalars.push_back(s_d);

            ScalarDescriptor s_k{ScalarDescriptor::Types::INT32};
            s_k.v.s32 = to_int32(n_keys.get_length());
            scalars.push_back(s_k);

            ScalarDescriptor s_q{ScalarDescriptor::Types::INT32};
            s_q.v.s32 = to_int32(n_queries.get_length());
            scalars.push_back(s_q);
        }
    }};
}

size_t SDPAMicroGenerator::get_tile_qsize(const KernelData& kernel_data) {
    OPENVINO_ASSERT(!kernel_data.micro_kernels.empty(), "[GPU] Invalid kernels passed to get_tile_qsize() function");

    const auto& gemms = kernel_data.micro_kernels;
    const auto wg_tile_q = gemms[kq_id]->p.getSetting("wg_tile_n");
    return wg_tile_q;
}

std::mutex SDPAMicroGenerator::m;
void SDPAMicroGenerator::init_microkernels(const kernel_impl_params& params,
                                           const sdpa_configuration& configuration,
                                           micro::Package& gemm_kq,
                                           micro::Package& gemm_vs,
                                           micro::Package& gemm_kcq,
                                           micro::Package& gemm_vcs,
                                           bool is_prefill,
                                           bool is_gqa_single_token) {
    // TODO: Remove once micro API is thread safe
    std::lock_guard<std::mutex> l(m);

    bool is_paged_attention = params.is_type<cldnn::paged_attention>();

    const auto& Q = params.input_layouts[0];
    const auto& K = (is_paged_attention && !is_prefill) ? params.input_layouts[3] : params.input_layouts[1];
    const auto& V = (is_paged_attention && !is_prefill) ? params.input_layouts[4] : params.input_layouts[2];
    const auto& out = params.output_layouts[0];
    const auto& out_ps = out.get_partial_shape();
    const auto& device_info = params.get_device_info();

    const auto k_head_size = micro_get_head_size(params, 1);
    const auto v_head_size = micro_get_head_size(params, 2);
    const auto d_max = get_d_max(k_head_size);

    const ov::Dimension n_keys = micro_get_seq_length(params, 1);
    const ov::Dimension n_queries = micro_get_seq_length(params, 0);
    const ov::Dimension n_values = ov::Dimension(ov::util::narrow_cast<ov::Dimension::value_type>(v_head_size));
    const auto head_num = micro_get_num_heads(params, 0);
    const auto batch = out_ps[0] * static_cast<ov::Dimension>(head_num);

    GPU_DEBUG_TRACE_DETAIL << "\nconfiguration.is_kv_compressed = " << configuration.is_kv_compressed << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "k_head_size = " << k_head_size << ", v_head_size = " << v_head_size << ", d_max = " << d_max << ", batch = " << batch << "\n";
    GPU_DEBUG_TRACE_DETAIL << "n_keys = " << n_keys.to_string() << ", n_queries = " << n_queries.to_string() << ", n_values = " << n_values.to_string() << "\n";

    /* Retrieve pre-tuned kernel configuration */
    sdpa_config_t* config = nullptr;
    bool thin_q = (!n_queries.is_dynamic() && n_queries.get_length() <= 16) || !is_prefill;
    if (is_paged_attention && !is_prefill) {
        thin_q = is_gqa_single_token;
    }
    bool is_integrated = device_info.dev_type == device_type::integrated_gpu;

    bool is_quantized =
        (K.data_type == ov::element::u8 || K.data_type == ov::element::i8) || (V.data_type == ov::element::u8 || V.data_type == ov::element::i8);
    int32_t nkeys_v = static_cast<int32_t>(n_keys.is_dynamic() ? 0 : n_keys.get_length());

    GPU_DEBUG_TRACE_DETAIL << "k_head_size = " << k_head_size << ", nkeys_v = " << nkeys_v << "\n";
    GPU_DEBUG_TRACE_DETAIL << "thin_q = " << thin_q << ", is_quantized = " << is_quantized << "\n";
    switch (device_info.arch) {
    case gpu_arch::xe_hpg: {
        config = choose_config_xehpg(static_cast<int32_t>(k_head_size), nkeys_v, thin_q, is_quantized, is_paged_attention, is_prefill);
        break;
    }
    case gpu_arch::xe2:
    case gpu_arch::xe3:
        config = choose_config_xe2(static_cast<int32_t>(k_head_size),
                                   nkeys_v,
                                   thin_q,
                                   is_quantized,
                                   is_integrated,
                                   is_paged_attention,
                                   is_prefill,
                                   static_cast<int32_t>(v_head_size),
                                   device_info.arch);
        break;
    case gpu_arch::xe3p:
        config = choose_config_xe3p(static_cast<int32_t>(k_head_size),
                                    nkeys_v,
                                    thin_q,
                                    is_quantized,
                                    is_integrated,
                                    is_paged_attention,
                                    is_prefill,
                                    static_cast<int32_t>(configuration.paged_attention_sliding_window),
                                    static_cast<int32_t>(v_head_size));
        break;
    default: {
        config = choose_config_xe2(static_cast<int32_t>(k_head_size),
                                   nkeys_v,
                                   thin_q,
                                   is_quantized,
                                   is_integrated,
                                   is_paged_attention,
                                   is_prefill,
                                   static_cast<int32_t>(v_head_size),
                                   device_info.arch);
        break;
    }
    }

    OPENVINO_ASSERT(config != nullptr);
    sdpa_config_t selected_cfg = *config;
    config = &selected_cfg;

    const auto wg_cfg = GPU_DEBUG_VALUE_OR(params.get_program().get_config().get_micro_sdpa_workgroup_config(), std::vector<int>{});
    if (wg_cfg.size() == 8) {
        config->unroll_m_kq = wg_cfg[0];
        config->unroll_n_kq = wg_cfg[1];
        config->unroll_m_vs = wg_cfg[2];
        config->unroll_n_vs = wg_cfg[3];
        config->wg_m_kq = wg_cfg[4];
        config->wg_n_kq = wg_cfg[5];
        config->wg_m_vs = wg_cfg[6];
        config->wg_n_vs = wg_cfg[7];
    } else if (!is_prefill && wg_cfg.size() >= 4) {
        config->wg_m_kq = wg_cfg[0];
        config->wg_n_kq = wg_cfg[1];
        config->wg_m_vs = wg_cfg[2];
        config->wg_n_vs = wg_cfg[3];
    }
    GPU_DEBUG_TRACE_DETAIL << "is_prefill=" << is_prefill << " single_token " << is_gqa_single_token << " Chosen config: " << config->unroll_m_kq << ", "
                           << config->unroll_n_kq << ", " << config->unroll_m_vs << ", " << config->unroll_n_vs << ", " << config->wg_m_kq << ", "
                           << config->wg_n_kq << ", " << config->wg_m_vs << ", " << config->wg_n_vs << std::endl;

    /* Get device information */
    micro::HWInformation hw_info{};
    hw_info.euCount = device_info.execution_units_count;
    hw_info.gmdid = device_info.ip_version;
    hw_info.systolicAvailable = device_info.supports_immad;
    hw_info.isEfficient64Bit = (device_info.arch >= gpu_arch::xe3p);

    const int sg_per_wg_cfg = config->wg_m_kq * config->wg_n_kq;
    void (*adjust_kq_512_ok)(micro::GEMMStrategy&) = nullptr;
    void (*adjust_kq_cap240)(micro::GEMMStrategy&) = [](micro::GEMMStrategy& s) {
        if (s.GRFs >= 256) {
            s.GRFs = 240;
        }
    };
    void (*adjust_kq_cap112)(micro::GEMMStrategy&) = [](micro::GEMMStrategy& s) {
        if (s.GRFs >= 128) {
            s.GRFs = 112;
        }
    };
    void (*adjust_vs_512_ok)(micro::GEMMStrategy&) = [](micro::GEMMStrategy& s) {
        s.dpasw |= s.fused;
    };
    void (*adjust_vs_cap240)(micro::GEMMStrategy&) = [](micro::GEMMStrategy& s) {
        if (s.GRFs >= 256) {
            s.GRFs = 240;
        }
        s.dpasw |= s.fused;
    };
    void (*adjust_vs_cap112)(micro::GEMMStrategy&) = [](micro::GEMMStrategy& s) {
        if (s.GRFs >= 128) {
            s.GRFs = 112;
        }
        s.dpasw |= s.fused;
    };

    /* Host kernel facts: the microkernel registers must not overlap the host thread payload,
     * and GRF sizing must leave room for host tiles live across ugemm calls. */
    const int kq_c_bytes = config->unroll_m_kq * config->unroll_n_kq * static_cast<int>(sizeof(float));
    const int vs_c_bytes = config->unroll_m_vs * config->unroll_n_vs * static_cast<int>(sizeof(float));
    const int softmax_bytes = 3 * config->unroll_n_kq * static_cast<int>(sizeof(float));
    const int host_live_bytes = kq_c_bytes + vs_c_bytes + softmax_bytes;
    const int sg_sz = static_cast<int>(get_subgroup_size(device_info.arch));
    const micro::HostPayload host{sg_sz, host_argument_bytes, host_live_bytes};
    const micro::HostPayload host_fallback{sg_sz, host_argument_bytes, 0};
    auto run_select = [&](micro::GEMMOptions& opts,
                          const micro::SizeParams& sz,
                          const micro::GEMMProblem& prob,
                          const std::vector<micro::StrategyRequirement>& reqs,
                          void (*adj)(micro::GEMMStrategy&)) -> micro::Package {
        try {
            return micro::select_gemm_microkernel(opts, host, hw_info, sz, prob, reqs, adj);
        } catch (const std::runtime_error&) {
            return micro::select_gemm_microkernel(opts, host_fallback, hw_info, sz, prob, reqs, adj);
        }
    };
    auto select_ukernel = [&](micro::GEMMOptions& opts,
                              const micro::SizeParams& sz,
                              const micro::GEMMProblem& prob,
                              const std::vector<micro::StrategyRequirement>& reqs,
                              bool is_vs) -> micro::Package {
        void (*adj)(micro::GEMMStrategy&) = is_vs ? (sg_per_wg_cfg <= 16 ? adjust_vs_512_ok : adjust_vs_cap240)
                                                  : (sg_per_wg_cfg <= 16 ? adjust_kq_512_ok : adjust_kq_cap240);
        auto pkg = run_select(opts, sz, prob, reqs, adj);
        if (sg_per_wg_cfg > 16 && pkg.grfMin > 256) {
            pkg = run_select(opts, sz, prob, reqs, is_vs ? adjust_vs_cap240 : adjust_kq_cap240);
        }
        if (sg_per_wg_cfg > 32 && pkg.grfMin > 128) {
            try {
                pkg = run_select(opts, sz, prob, reqs, is_vs ? adjust_vs_cap112 : adjust_kq_cap112);
            } catch (const std::runtime_error&) {
            }
        }
        return pkg;
    };

    /* Set up GEMMProblem structure for first GEMM: K^T * Q */
    micro::GEMMProblem problem;
    problem.Ta_ext = convert_type(K.data_type);
    problem.Tb_ext = convert_type(Q.data_type);

    // INT4 cache is byte-backed, so use its logical precision rather than the physical layout type.
    const auto kv_cache_precision = is_paged_attention ? params.get_program().get_config().get_kv_cache_precision()
                                                       : params.typed_desc<scaled_dot_product_attention>()->quantization_attributes.quantization_dt;
    const bool is_int4_kv_cache = data_type_traits::is_i4_u4(kv_cache_precision);

    if (is_int4_kv_cache && (!is_paged_attention || !is_prefill)) {
        problem.Ta_ext = convert_type(kv_cache_precision);
    }

    problem.Ta = problem.Tb = (Q.data_type == ov::element::bf16) ? micro::Type::bf16 : micro::Type::f16;
    problem.Tc = problem.Tc_ext = micro::Type::f32;
    problem.Ts = problem.Tc;

    auto problem_kq = problem;
    // Both INT4 and INT8 K cache use dim order {0,1,3,2} (column-major / Layout::N).
    problem_kq.A.layout = (is_paged_attention && !is_prefill) ? micro::MatrixLayout::N : micro::MatrixLayout::T;

    /* Set up microkernel options */
    micro::GEMMOptions opts_kq;
    opts_kq.localB = true;
    opts_kq.slmPtr = true;

    const bool use_asymmetric_quantization = configuration.use_asymmetric_quantization;

    if (is_paged_attention && !is_prefill && is_quantized) {
        if (!is_int4_kv_cache) {
            problem.Ta = micro::Type::s8;
        }

        const auto scale_dt = convert_type(ov::element::f16);
        problem_kq.Ta_scale = scale_dt;
        problem_kq.A_scale.setAlignment(scale_dt.size());
        problem_kq.A_scale.layout = micro::MatrixLayout::N;
        problem_kq.asPtrDims = 2;

        const auto zp_dt = convert_type(ov::element::f16);
        problem_kq.Tao = zp_dt;
        problem_kq.AO.setAlignment(zp_dt.size());
        problem_kq.AO.layout = micro::MatrixLayout::N;
        problem_kq.aoPtrDims = 2;
        problem_kq.aOffset = micro::ABOffset::Calc;

        auto pa_desc = params.typed_desc<paged_attention>();
        if (is_int4_kv_cache) {
            // INT4 BY_CHANNEL: per-channel quantization (one scale/zp per head dim for all tokens in block)
            // Same quantization grouping as INT8 BY_CHANNEL.
            problem_kq.aqGroupM = config->unroll_m_kq * config->wg_m_kq;
            problem_kq.aqGroupK = 1;
            // BY_CHANNEL scales: Layout::N (stride-1 between rows, ldkq stride between columns)
        } else if (pa_desc->is_key_by_channel) {
            problem_kq.aqGroupM = config->unroll_m_kq * config->wg_m_kq;
            problem_kq.aqGroupK = 1;
        } else {
            problem_kq.aqGroupM = 1;
            problem_kq.aqGroupK = static_cast<int>(k_head_size);
        }

        opts_kq.scaleA = true;
        opts_kq.offsetA = true;
    } else {
        const auto key_cache_id = micro_get_key_cache_id(params);

        // Per-channel key scales are folded into Q instead of being applied to K, and for asymmetric
        // quantization the key zero point is dropped with them; see micro_fold_key_scales_into_q(),
        // which get_jit_constants() consults as well so the two agree on whether the micro-kernel
        // takes quantization arguments.
        const bool fold_key_scales_into_q = micro_fold_key_scales_into_q(params, configuration.is_kv_compressed, use_asymmetric_quantization);

        if (configuration.is_kv_compressed && !kq_common_scales && !fold_key_scales_into_q) {
            const auto& key_cache_comp_scale = params.input_layouts[key_cache_id];
            const auto scale_dt = convert_type(key_cache_comp_scale.data_type);
            problem_kq.Ta_scale = scale_dt;
            problem_kq.A_scale.setAlignment(scale_dt.size());
            problem_kq.A_scale.layout = micro::MatrixLayout::N;
            problem_kq.asPtrDims = 2;
            GPU_DEBUG_TRACE_DETAIL << "kq: key_cache_id = " << key_cache_id << std::endl;
        }

        if (configuration.is_kv_compressed && use_asymmetric_quantization && !fold_key_scales_into_q) {
            const auto& key_cache_comp_zp = params.input_layouts[key_cache_id + 2];
            const auto zp_dt = convert_type(key_cache_comp_zp.data_type);
            problem_kq.Tao = zp_dt;
            problem_kq.AO.setAlignment(zp_dt.size());
            problem_kq.AO.layout = micro::MatrixLayout::N;
            problem_kq.aoPtrDims = kq_common_zp ? 0 : 2;
            problem_kq.aOffset = micro::ABOffset::Calc;
        }

        if (configuration.is_kv_compressed && !fold_key_scales_into_q) {
            const auto& key_cache_comp_scale_layout = params.input_layouts[key_cache_id];
            const auto key_scale_groups = key_cache_comp_scale_layout.get_partial_shape()[3].get_length();
            const auto key_group_size = k_head_size / key_scale_groups;
            // KQ GEMM: A=K[M=seq_k, K=head_size]. Per-token scales only (the per-channel case is
            // folded into Q above): each token has its own scale, so aqGroupM = 1.
            problem_kq.aqGroupM = 1;
            problem_kq.aqGroupK = (kq_common_scales || kq_common_zp) ? 1 : static_cast<int>(key_group_size);
        }

        opts_kq.scaleA = configuration.is_kv_compressed && !kq_common_scales && !fold_key_scales_into_q;
        opts_kq.offsetA = configuration.is_kv_compressed && use_asymmetric_quantization && !fold_key_scales_into_q;
    }

    problem_kq.B.layout = micro::MatrixLayout::Pr;
    problem_kq.C.layout = micro::MatrixLayout::T;
    problem_kq.A.setAlignment(micro::alignment_for_ld(static_cast<int>(k_head_size * problem_kq.Ta_ext)));
    if (is_paged_attention && !is_prefill) {
        auto pa_desc = params.typed_desc<paged_attention>();
        const auto paged_attention_block_size = static_cast<int>(paged_attention::block_size);
        if (is_int4_kv_cache) {
            // INT4 BY_CHANNEL Layout::N: lda = packed_block_bytes + scales
            // = block_size * u4 + 4 = 16 * 0.5 + 4 = 12 bytes
            problem_kq.A.setAlignment(paged_attention_block_size * problem.Ta_ext + 4);
        } else {
            problem_kq.A.setAlignment(paged_attention_block_size * problem.Ta);
            if (is_quantized && pa_desc->is_key_by_channel) {
                problem_kq.A.setAlignment(paged_attention_block_size * problem.Ta + 4);  // scale - 2 bytes, zp - 2 bytes
            }
        }
    }
    problem_kq.B.setAlignment(64);  // Q is packed in VNNI format in SLM
    problem_kq.B.crosspack = 2;
    problem_kq.B.tileR = static_cast<uint16_t>(d_max);
    problem_kq.B.tileC = static_cast<uint16_t>(get_subgroup_size(device_info.arch));

    /* Set up problem size information */
    micro::SizeParams sizes;
    sizes.m = n_keys.is_dynamic() ? 0 : n_keys.get_length();
    sizes.n = n_queries.is_dynamic() ? 0 : n_queries.get_length();
    sizes.k = static_cast<int64_t>(k_head_size);
    sizes.batch = batch.is_dynamic() ? 0 : batch.get_length();

    GPU_DEBUG_TRACE_DETAIL << "kq: sizes = {" << sizes.m << ", " << sizes.n << ", " << sizes.k << ", " << sizes.batch << "}\n";
    GPU_DEBUG_TRACE_DETAIL << "config->wg_m_kq = " << config->wg_m_kq << ", config->wg_n_kq = " << config->wg_n_kq << std::endl;
    GPU_DEBUG_TRACE_DETAIL << "config->unroll_m_kq = " << config->unroll_m_kq << ", config->unroll_n_kq = " << config->unroll_n_kq << std::endl;

    /* Set up microkernel requirements */
    std::vector<micro::StrategyRequirement> reqs_kq;
    reqs_kq.push_back(micro::StrategyRequirement::UnrollM == config->unroll_m_kq);
    reqs_kq.push_back(micro::StrategyRequirement::UnrollN == config->unroll_n_kq);
    reqs_kq.push_back(micro::StrategyRequirement::WGM == config->wg_m_kq);
    reqs_kq.push_back(micro::StrategyRequirement::WGN == config->wg_n_kq);

    /* Ask microkernel provider for microkernel */
    try {
        gemm_kq = select_ukernel(opts_kq, sizes, problem_kq, reqs_kq, false);
    } catch (const std::runtime_error& ex) {
        GPU_DEBUG_TRACE_DETAIL << "Can't create KQ sdpa_micro kernel: " << ex.what() << "\n";
        throw;
    }

    if (!is_prefill && !is_gqa_single_token) {
        /* Update for optional GEMM: Kc*Q */
        opts_kq.scaleA = false;
        opts_kq.offsetA = false;

        auto problem_kcq = problem;
        problem_kcq.Ta_ext = convert_type(Q.data_type);
        problem_kcq.A.layout = micro::MatrixLayout::T;
        problem_kcq.B.layout = micro::MatrixLayout::Pr;
        problem_kcq.C.layout = micro::MatrixLayout::T;
        problem_kcq.A.setAlignment(micro::alignment_for_ld(static_cast<int>(k_head_size * problem.Ta)));
        problem_kcq.B.setAlignment(64);  // Q is packed in VNNI format in SLM
        problem_kcq.B.crosspack = 2;
        problem_kcq.B.tileR = static_cast<uint16_t>(d_max);
        problem_kcq.B.tileC = static_cast<uint16_t>(get_subgroup_size(device_info.arch));

        GPU_DEBUG_TRACE_DETAIL << "kcq: sizes = {" << sizes.m << ", " << sizes.n << ", " << sizes.k << ", " << sizes.batch << "}\n";

        /* Ask microkernel provider for microkernel */
        try {
            gemm_kcq = select_ukernel(opts_kq, sizes, problem_kcq, reqs_kq, false);
        } catch (const std::runtime_error& ex) {
            GPU_DEBUG_TRACE_DETAIL << "Can't create KcQ sdpa_micro kernel: " << ex.what() << "\n";
            throw;
        }
    }

    /* Set up microkernel options */
    micro::GEMMOptions opts_vs;
    opts_vs.localB = true;
    opts_vs.slmPtr = true;

    /* Update for second GEMM: V*S */
    auto problem_vs = problem;
    problem_vs.Ta_ext = convert_type(V.data_type);
    if (is_int4_kv_cache && (!is_paged_attention || !is_prefill)) {
        problem_vs.Ta_ext = convert_type(kv_cache_precision);
    }
    const bool transpose_v = micro_is_v_transposed(params);
    problem_vs.A.layout = transpose_v ? micro::MatrixLayout::T : micro::MatrixLayout::N;

    if (is_paged_attention && !is_prefill && is_quantized) {
        auto scale_dt = convert_type(ov::element::f16);
        problem_vs.Ta_scale = scale_dt;
        problem_vs.A_scale.setAlignment(scale_dt.size());
        problem_vs.A_scale.layout = micro::MatrixLayout::N;
        problem_vs.asPtrDims = 2;

        auto zp_dt = convert_type(ov::element::f16);
        problem_vs.Tao = zp_dt;
        problem_vs.AO.setAlignment(zp_dt.size());
        problem_vs.AO.layout = micro::MatrixLayout::N;
        problem_vs.aoPtrDims = 2;
        problem_vs.aOffset = micro::ABOffset::Calc;

        problem_vs.aqGroupM = static_cast<int>(v_head_size);
        problem_vs.aqGroupK = 1;

        // NOTE: V*S scale Layout stays ::N (the default set above), which is correct.
        // V*S A = V[m=head_dim, k=tokens], so per-token scales form a [1, tokens] matrix.
        // With Layout::N: scale(0, token) = base + token * ldvq = 68-byte stride. Correct.
        // (Layout::T would give stride-1 = 2-byte intervals, which is wrong.)
        // This differs from K*Q where A = K[m=tokens, k=head_dim], scale is [tokens, 1],
        // and Layout::T is needed to get the token stride via ldkq.

        opts_vs.scaleA = true;
        opts_vs.offsetA = true;
    } else {
        const auto value_cache_id = micro_get_value_cache_id(params);

        // Per-channel value scales and zero points are applied in the epilogue instead of inside the
        // VS GEMM, which then needs no quantization arguments at all; see
        // micro_fold_value_scales_into_output(), which get_jit_constants() consults as well so the
        // two agree on the micro-kernel's signature.
        const bool fold_value_scales = micro_fold_value_scales_into_output(params, configuration.is_kv_compressed);

        if (configuration.is_kv_compressed && !vs_common_scales && !fold_value_scales) {
            const auto& value_cache_comp_scale = params.input_layouts[value_cache_id];
            auto scale_dt = convert_type(value_cache_comp_scale.data_type);
            problem_vs.Ta_scale = scale_dt;
            problem_vs.A_scale.setAlignment(scale_dt.size());
            problem_vs.A_scale.layout = micro::MatrixLayout::N;
            problem_vs.asPtrDims = 2;
            GPU_DEBUG_TRACE_DETAIL << "vs: value_cache_id = " << value_cache_id << std::endl;
        }

        if (configuration.is_kv_compressed && use_asymmetric_quantization && !fold_value_scales) {
            const auto& value_cache_comp_zp = params.input_layouts[value_cache_id + 2];
            auto zp_dt = convert_type(value_cache_comp_zp.data_type);
            problem_vs.Tao = zp_dt;
            problem_vs.AO.setAlignment(zp_dt.size());
            problem_vs.AO.layout = micro::MatrixLayout::N;
            problem_vs.aoPtrDims = vs_common_zp ? 0 : 2;
            problem_vs.aOffset = micro::ABOffset::Calc;
        }

        if (configuration.is_kv_compressed && !fold_value_scales) {
            const auto& value_cache_comp_scale_layout = params.input_layouts[value_cache_id];
            const auto val_scale_seq = value_cache_comp_scale_layout.get_partial_shape()[2].get_length();
            const auto val_scale_groups = value_cache_comp_scale_layout.get_partial_shape()[3].get_length();
            const auto val_group_size = v_head_size / val_scale_groups;
            // VS GEMM: A=V[M=head_size, K=seq_k]
            // Per-channel broadcast (seq=1): each head_size row has own scale, all tokens share it
            //   -> aqGroupM = group_size, aqGroupK >= k_chunk (bounded by wg_tile_m)
            // Per-token (seq>1): all head_size share one scale per token
            //   -> aqGroupM = head_size (don't vary per head_size), aqGroupK = 1 (vary per token)
            if (val_scale_seq == 1) {
                problem_vs.aqGroupM = (vs_common_scales || vs_common_zp) ? 1 : static_cast<int>(val_group_size);
                problem_vs.aqGroupK = config->unroll_m_kq * config->wg_m_kq;
            } else {
                problem_vs.aqGroupM = (vs_common_scales || vs_common_zp) ? 1 : static_cast<int>(micro::rnd_up_pow2(v_head_size));
                problem_vs.aqGroupK = 1;
            }
        }

        opts_vs.scaleA = configuration.is_kv_compressed && !vs_common_scales && !fold_value_scales;
        opts_vs.offsetA = configuration.is_kv_compressed && use_asymmetric_quantization && !fold_value_scales;
    }

    problem_vs.B.layout = micro::MatrixLayout::Pr;
    problem_vs.C.layout = micro::MatrixLayout::N;

    if (is_int4_kv_cache && is_paged_attention && !is_prefill) {
        // INT4 V: ldv = packed_head_bytes + scales = v_head_size * u4 + 4 = 68
        problem_vs.A.setAlignment(static_cast<int>(v_head_size * problem_vs.Ta_ext) + 4);
    } else if (transpose_v) {
        problem_vs.A.setAlignment(problem_vs.Ta_ext.size());
    } else {
        problem_vs.A.setAlignment(micro::alignment_for_ld(static_cast<int>(v_head_size * problem_vs.Ta_ext)));
    }

    problem_vs.B.setAlignment(64);  // S is packed in SLM
    problem_vs.B.crosspack = 16;
    sizes.m = n_values.is_dynamic() ? -1 : n_values.get_length();
    sizes.n = gemm_kq.getSetting("wg_tile_n");
    sizes.k = gemm_kq.getSetting("wg_tile_m");

    GPU_DEBUG_TRACE_DETAIL << "vs: sizes = {" << sizes.m << ", " << sizes.n << ", " << sizes.k << ", " << sizes.batch << "}\n";

    /* Set up special kernel requirements */
    std::vector<micro::StrategyRequirement> reqs_vs;
    reqs_vs.push_back(micro::StrategyRequirement::UnrollM == config->unroll_m_vs);
    reqs_vs.push_back(micro::StrategyRequirement::UnrollN == config->unroll_n_vs);
    reqs_vs.push_back(micro::StrategyRequirement::WGM == config->wg_m_vs);
    reqs_vs.push_back(micro::StrategyRequirement::WGN == config->wg_n_vs);

    /* Ask microkernel provider for microkernel */
    try {
        gemm_vs = select_ukernel(opts_vs, sizes, problem_vs, reqs_vs, true);
    } catch (const std::runtime_error& ex) {
        GPU_DEBUG_TRACE_DETAIL << "Can't create VS sdpa_micro kernel: " << ex.what() << "\n";
        throw;
    }

    if (!is_prefill && !is_gqa_single_token) {
        /* Update for optional GEMM: Vc*S */
        opts_vs.scaleA = false;
        opts_vs.offsetA = false;

        auto problem_vcs = problem;
        problem_vcs.Ta_ext = convert_type(Q.data_type);
        problem_vcs.A.layout = micro::MatrixLayout::N;

        problem_vcs.B.layout = micro::MatrixLayout::Pr;
        problem_vcs.C.layout = micro::MatrixLayout::N;
        problem_vcs.A.setAlignment(micro::alignment_for_ld(static_cast<int>(v_head_size * problem.Ta)));
        problem_vcs.B.setAlignment(64);  // S is packed in SLM
        problem_vcs.B.crosspack = 16;
        sizes.m = n_values.is_dynamic() ? -1 : n_values.get_length();
        sizes.n = gemm_kq.getSetting("wg_tile_n");
        sizes.k = gemm_kq.getSetting("wg_tile_m");

        GPU_DEBUG_TRACE_DETAIL << "vcs: sizes = {" << sizes.m << ", " << sizes.n << ", " << sizes.k << ", " << sizes.batch << "}\n";

        /* Ask microkernel provider for microkernel */
        try {
            gemm_vcs = select_ukernel(opts_vs, sizes, problem_vcs, reqs_vs, true);
        } catch (const std::runtime_error& ex) {
            GPU_DEBUG_TRACE_DETAIL << "Can't create VcS sdpa_micro kernel: " << ex.what() << "\n";
            throw;
        }
    }
}
}  // namespace ov::intel_gpu::ocl
#endif
