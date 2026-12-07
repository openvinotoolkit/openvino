// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#if VEC_BLK_SIZE == 1
#    define INPUT_VEC_TYPE           INPUT0_TYPE
#    define VLOAD(off, ptr)          (*(ptr))
#    define VSTORE(val, off, ptr)    (*(ptr) = (val))
#else
#    define INPUT_VEC_TYPE           MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_BLK_SIZE)
#    define VLOAD                    CAT(vload, VEC_BLK_SIZE)
#    define VSTORE                   CAT(vstore, VEC_BLK_SIZE)
#endif

#if defined(MOE_GATHER_PUSH_ROW_LUT)
// Token-major push gather: each work-group reads one source token row once and scatters
// its coalesced vectors to the ACTIVE_EXPERTS destination rows given by row_lut.
KERNEL(moe_gather_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* row_lut,
    __global OUTPUT_TYPE* output
)
{
    const ulong token_id = (ulong)get_group_id(0);
    const uint lid = (uint)get_local_id(0);
    const uint lws = (uint)get_local_size(0);

    __local int dst_rows[ACTIVE_EXPERTS];
    for (uint k = lid; k < (uint)ACTIVE_EXPERTS; k += lws) {
        dst_rows[k] = (int)row_lut[token_id * (ulong)ACTIVE_EXPERTS + (ulong)k];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const ulong src_base = token_id * (ulong)HIDDEN_SIZE;
    const uint vec_limit = ((uint)HIDDEN_SIZE / (uint)VEC_BLK_SIZE) * (uint)VEC_BLK_SIZE;

    for (uint col = lid * (uint)VEC_BLK_SIZE; col < vec_limit; col += lws * (uint)VEC_BLK_SIZE) {
        const INPUT_VEC_TYPE val = VLOAD(0, &input[src_base + (ulong)col]);
        #pragma unroll
        for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int dst_row = dst_rows[k];
            if (dst_row >= 0) {
                VSTORE(val, 0, &output[(ulong)(uint)dst_row * (ulong)HIDDEN_SIZE + (ulong)col]);
            }
        }
    }

#if (HIDDEN_SIZE % VEC_BLK_SIZE) != 0
    const uint tail_col = vec_limit + lid;
    if (tail_col < (uint)HIDDEN_SIZE) {
        const OUTPUT_TYPE tail_val = (OUTPUT_TYPE)input[src_base + (ulong)tail_col];
        for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int dst_row = dst_rows[k];
            if (dst_row >= 0) {
                output[(ulong)(uint)dst_row * (ulong)HIDDEN_SIZE + (ulong)tail_col] = tail_val;
            }
        }
    }
#endif
}
#else
KERNEL(moe_gather_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* token_indices,
    __global OUTPUT_TYPE* output
)
{
    const ulong token_group_id = (ulong)get_group_id(0);
    const uint lid = (uint)get_local_id(0);
    const uint lws = (uint)get_local_size(0);
    const long raw_token_idx = (long)token_indices[token_group_id];
    const ulong dst_base = token_group_id * (ulong)HIDDEN_SIZE;

    if (raw_token_idx < 0) {
        for (uint col = lid; col < (uint)HIDDEN_SIZE; col += lws) {
            output[dst_base + (ulong)col] = (OUTPUT_TYPE)0;
        }
        return;
    }

    const ulong src_base = (ulong)raw_token_idx * (ulong)HIDDEN_SIZE;
    const uint vec_limit = ((uint)HIDDEN_SIZE / (uint)VEC_BLK_SIZE) * (uint)VEC_BLK_SIZE;

    for (uint col = lid * (uint)VEC_BLK_SIZE; col < vec_limit; col += lws * (uint)VEC_BLK_SIZE) {
        VSTORE(VLOAD(0, &input[src_base + (ulong)col]), 0, &output[dst_base + (ulong)col]);
    }

#if (HIDDEN_SIZE % VEC_BLK_SIZE) != 0
    const uint tail_col = vec_limit + lid;
    if (tail_col < (uint)HIDDEN_SIZE) {
        output[dst_base + (ulong)tail_col] = input[src_base + (ulong)tail_col];
    }
#endif
}
#endif

#undef INPUT_VEC_TYPE
#undef VLOAD
#undef VSTORE
