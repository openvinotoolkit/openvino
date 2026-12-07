// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#define VLOAD CAT(vload, VEC_BLK_SIZE)
#define VSTORE CAT(vstore, VEC_BLK_SIZE)
#define INPUT_VEC_TYPE  MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_BLK_SIZE)
#define OUTPUT_VEC_TYPE MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_BLK_SIZE)

KERNEL(moe_scatter_reduction_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* experts_per_token,
    const __global INPUT2_TYPE* expert_weights,
    const __global INPUT3_TYPE* tokens_per_expert,
    const __global INPUT4_TYPE* experts_start_offset,
    const __global INPUT5_TYPE* tokens_len_per_expert,
    const __global INPUT6_TYPE* experts_ids,
    __global OUTPUT_TYPE* output
)
{
    const ulong token_group_id = (ulong)get_group_id(0);
    const uint lid = (uint)get_local_id(0);
    const uint lws = (uint)get_local_size(0);

    __local uint start_offset_index[ACTIVE_EXPERTS];
    __local uint expert_input_offsets[ACTIVE_EXPERTS];
    __local INPUT2_TYPE local_expert_weights[ACTIVE_EXPERTS];

    for (uint k = lid; k < (uint)ACTIVE_EXPERTS; k += lws) {
        start_offset_index[k] = (uint)UINT_MAX;
        expert_input_offsets[k] = (uint)UINT_MAX;
        local_expert_weights[k] = expert_weights[token_group_id * (ulong)ACTIVE_EXPERTS + (ulong)k];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel lookup of each active expert's slot and sorted binary search over tokens_per_expert.
    for (uint k = lid; k < (uint)ACTIVE_EXPERTS; k += lws) {
        const INPUT1_TYPE expert_id = experts_per_token[token_group_id * (ulong)ACTIVE_EXPERTS + (ulong)k];
        const int num_used = (int)INPUT6_BATCH_NUM;
        int slot = -1;

        if (num_used > 0) {
            int lo = 0;
            int hi = num_used;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (experts_ids[mid] < (INPUT6_TYPE)expert_id) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            if (lo < num_used && experts_ids[lo] == (INPUT6_TYPE)expert_id) {
                slot = lo;
            } else {
                for (int s = 0; s < num_used; ++s) {
                    if (experts_ids[s] == (INPUT6_TYPE)expert_id) {
                        slot = s;
                        break;
                    }
                }
            }
        }

        if (slot >= 0) {
            start_offset_index[k] = (uint)slot;
            const int token_len = (int)tokens_len_per_expert[slot];
#if ONEDNN_GROUPED_GEMM_USED
            const int matched_expert = (int)experts_ids[slot];
            const uint expert_offset = (matched_expert == 0) ? 0u : (uint)experts_start_offset[matched_expert - 1];
#else
            const uint expert_offset = (uint)experts_start_offset[slot];
#endif
            if (token_len > 0) {
                uint t_lo = 0u;
                uint t_hi = (uint)token_len;
                const INPUT3_TYPE target = (INPUT3_TYPE)token_group_id;
                while (t_lo < t_hi) {
                    const uint t_mid = (t_lo + t_hi) >> 1;
                    if (tokens_per_expert[expert_offset + t_mid] < target) {
                        t_lo = t_mid + 1u;
                    } else {
                        t_hi = t_mid;
                    }
                }
                if (t_lo < (uint)token_len && tokens_per_expert[expert_offset + t_lo] == target) {
                    expert_input_offsets[k] = expert_offset + t_lo;
                }
            }
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Workgroup-uniform check: only enters parallel linear fallback if tokens_per_expert was unsorted.
    bool needs_linear_scan = false;
    #pragma unroll
    for (uint i = 0u; i < (uint)ACTIVE_EXPERTS; ++i) {
        if (start_offset_index[i] != (uint)UINT_MAX && expert_input_offsets[i] == (uint)UINT_MAX) {
            needs_linear_scan = true;
        }
    }

    if (needs_linear_scan) {
        const INPUT3_TYPE target = (INPUT3_TYPE)token_group_id;
        for (uint i = 0u; i < (uint)ACTIVE_EXPERTS; ++i) {
            const uint slot = start_offset_index[i];
            if (slot == (uint)UINT_MAX || expert_input_offsets[i] != (uint)UINT_MAX) {
                continue;
            }
            const uint token_len = (uint)tokens_len_per_expert[slot];
#if ONEDNN_GROUPED_GEMM_USED
            const int matched_expert = (int)experts_ids[slot];
            const uint expert_offset = (matched_expert == 0) ? 0u : (uint)experts_start_offset[matched_expert - 1];
#else
            const uint expert_offset = (uint)experts_start_offset[slot];
#endif
            for (uint tid = lid; tid < token_len; tid += lws) {
                if (tokens_per_expert[expert_offset + tid] == target) {
                    expert_input_offsets[i] = expert_offset + tid;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    OUTPUT_VEC_TYPE output_vec[BATCHES_PER_THREAD];
    #pragma unroll
    for (uint j = 0u; j < (uint)BATCHES_PER_THREAD; ++j) {
        output_vec[j] = TO_OUTPUT_TYPE(0);
    }

    for (uint i = 0u; i < (uint)ACTIVE_EXPERTS; ++i) {
        const uint input_offset = expert_input_offsets[i];
        if (input_offset == (uint)UINT_MAX) {
            continue;
        }

        const INPUT2_TYPE expert_weight = local_expert_weights[i];
        const ulong in_row_base = (ulong)input_offset * (ulong)HIDDEN_SIZE;

        #pragma unroll
        for (uint j = 0u; j < (uint)BATCHES_PER_THREAD; ++j) {
            const uint col = (lid + j * lws) * (uint)VEC_BLK_SIZE;
            if (col + (uint)VEC_BLK_SIZE <= (uint)HIDDEN_SIZE) {
                INPUT_VEC_TYPE input_data = VLOAD(0, &input[in_row_base + (ulong)col]);
                input_data *= expert_weight;
                output_vec[j] += input_data;
            }
        }
    }

    const ulong out_row_base = token_group_id * (ulong)HIDDEN_SIZE;
    #pragma unroll
    for (uint j = 0u; j < (uint)BATCHES_PER_THREAD; ++j) {
        const uint col = (lid + j * lws) * (uint)VEC_BLK_SIZE;
        if (col + (uint)VEC_BLK_SIZE <= (uint)HIDDEN_SIZE) {
            VSTORE(output_vec[j], 0, &output[out_row_base + (ulong)col]);
        }
    }
}

#undef VLOAD
#undef VSTORE
#undef INPUT_VEC_TYPE
#undef OUTPUT_VEC_TYPE
