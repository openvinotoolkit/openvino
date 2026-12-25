// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"

#if VEC_BLK_SIZE == 1
#define VLOAD(offset, ptr)         ((ptr)[offset])
#define VSTORE(val, offset, ptr)   ((ptr)[offset] = (val))
#else
#define VLOAD  CAT(vload,  VEC_BLK_SIZE)
#define VSTORE CAT(vstore, VEC_BLK_SIZE)
#endif
#define INPUT_VEC_TYPE  MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_BLK_SIZE)
#define OUTPUT_VEC_TYPE MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_BLK_SIZE)
// The last work-items of a row can be past HIDDEN_SIZE when the vector blocks do not split evenly between them
#ifndef HIDDEN_SIZE_TAIL
#define HIDDEN_SIZE_TAIL 0
#endif
#if HIDDEN_SIZE_TAIL
#define IN_HIDDEN(h) ((h) < HIDDEN_SIZE)
#else
#define IN_HIDDEN(h) 1
#endif

// Weighted reduction of the expert-major GEMM output back into token order.
//
// Input rows are grouped by expert, so the row holding the (token, k)-th expert output cannot be
// derived from the token id alone. `row_lut` is the host-built inverse of the gather order:
// row_lut[token * ACTIVE_EXPERTS + k] is that row, or negative when the pair is unused. It
// replaces the per-token linear search over the expert token lists.
#ifdef SCATTER_SG_SIZE
__attribute__((intel_reqd_sub_group_size(SCATTER_SG_SIZE)))
#endif
KERNEL(moe_scatter_reduction_row_lut)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* expert_weights,
    const __global INPUT2_TYPE* row_lut,
    __global OUTPUT_TYPE* output
)
{
    const uint token = (uint)get_group_id(0);

#if defined(SCATTER_BLOCK_U4) && SCATTER_BLOCK_U4
    const uint tid = (uint)get_local_id(0);
#    if defined(SCATTER_SG_SIZE) && (ACTIVE_EXPERTS <= SCATTER_SG_SIZE)
    const uint sg_lid = get_sub_group_local_id();
    int my_row = -1;
    float my_weight = 0.0f;
    if (sg_lid < (uint)ACTIVE_EXPERTS) {
        my_row = row_lut[(size_t)token * ACTIVE_EXPERTS + sg_lid];
        my_weight = (float)expert_weights[(size_t)token * ACTIVE_EXPERTS + sg_lid];
    }
#        define GET_SCATTER_ROW(k_idx)    sub_group_broadcast(my_row, (k_idx))
#        define GET_SCATTER_WEIGHT(k_idx) sub_group_broadcast(my_weight, (k_idx))
#    else
#        define GET_SCATTER_ROW(k_idx)    (row_lut[(size_t)token * ACTIVE_EXPERTS + (k_idx)])
#        define GET_SCATTER_WEIGHT(k_idx) ((float)expert_weights[(size_t)token * ACTIVE_EXPERTS + (k_idx)])
#    endif

    __global half* out_row = output + (size_t)token * (size_t)HIDDEN_SIZE;
    const bool aligned16 = ((((ulong)input | (ulong)output) & 15ul) == 0ul);
    if (aligned16) {
        const uint sg_id = sub_group_broadcast((uint)get_sub_group_id(), 0);
        const uint col_off = sg_id * 256u;
        float8 acc = (float8)(0.0f);
#    if defined(SCATTER_SG_SIZE) && (ACTIVE_EXPERTS <= SCATTER_SG_SIZE)
        const bool all_valid = sub_group_all((sg_lid >= (uint)ACTIVE_EXPERTS) || (my_row >= 0));
        if (all_valid) {
#        if ACTIVE_EXPERTS >= 2
            unroll_for (uint k2 = 0u; k2 < (uint)(ACTIVE_EXPERTS / 2); ++k2) {
                const uint k = k2 * 2u;
                const int r0 = GET_SCATTER_ROW(k);
                const int r1 = GET_SCATTER_ROW(k + 1u);
                const float w0 = GET_SCATTER_WEIGHT(k);
                const float w1 = GET_SCATTER_WEIGHT(k + 1u);
                const uint4 u0 = intel_sub_group_block_read4((const __global uint*)(input + (size_t)r0 * (size_t)HIDDEN_SIZE + col_off));
                const uint4 u1 = intel_sub_group_block_read4((const __global uint*)(input + (size_t)r1 * (size_t)HIDDEN_SIZE + col_off));
                acc = fma(convert_float8(as_half8(u0)), (float8)(w0), acc);
                acc = fma(convert_float8(as_half8(u1)), (float8)(w1), acc);
            }
#        endif
#        if (ACTIVE_EXPERTS % 2) != 0
            {
                const uint k = (uint)(ACTIVE_EXPERTS - 1);
                const int r0 = GET_SCATTER_ROW(k);
                const float w0 = GET_SCATTER_WEIGHT(k);
                const uint4 u0 = intel_sub_group_block_read4((const __global uint*)(input + (size_t)r0 * (size_t)HIDDEN_SIZE + col_off));
                acc = fma(convert_float8(as_half8(u0)), (float8)(w0), acc);
            }
#        endif
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int row = GET_SCATTER_ROW(k);
                if (row >= 0) {
                    const float w = GET_SCATTER_WEIGHT(k);
                    const __global half* in_row = input + (size_t)row * (size_t)HIDDEN_SIZE;
                    const uint4 u4 = intel_sub_group_block_read4((const __global uint*)(in_row + col_off));
                    acc = fma(convert_float8(as_half8(u4)), (float8)(w), acc);
                }
            }
        }
#    else
        unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int row = GET_SCATTER_ROW(k);
            if (row >= 0) {
                const float w = GET_SCATTER_WEIGHT(k);
                const __global half* in_row = input + (size_t)row * (size_t)HIDDEN_SIZE;
                const uint4 u4 = intel_sub_group_block_read4((const __global uint*)(in_row + col_off));
                acc = fma(convert_float8(as_half8(u4)), (float8)(w), acc);
            }
        }
#    endif
        const uint4 out_u4 = as_uint4(convert_half8_rte(acc));
        intel_sub_group_block_write4((__global uint*)(out_row + col_off), out_u4);
    } else {
        for (uint col4 = tid; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)SCATTER_LWS) {
            float4 acc = (float4)(0.0f);
            for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int row = GET_SCATTER_ROW(k);
                if (row >= 0) {
                    const float w = GET_SCATTER_WEIGHT(k);
                    const half4 in_h4 = vload4((size_t)col4, input + (size_t)row * (size_t)HIDDEN_SIZE);
                    acc = fma(convert_float4(in_h4), (float4)(w), acc);
                }
            }
            vstore4(convert_half4_rte(acc), (size_t)col4, out_row);
        }
    }
#    undef GET_SCATTER_WEIGHT
#    undef GET_SCATTER_ROW
#elif defined(SCATTER_BLOCK_U2) && SCATTER_BLOCK_U2
    const uint tid = (uint)get_local_id(0);
#    if defined(SCATTER_SG_SIZE) && (ACTIVE_EXPERTS <= SCATTER_SG_SIZE)
    const uint sg_lid = get_sub_group_local_id();
    int my_row = -1;
    float my_weight = 0.0f;
    if (sg_lid < (uint)ACTIVE_EXPERTS) {
        my_row = row_lut[(size_t)token * ACTIVE_EXPERTS + sg_lid];
        my_weight = (float)expert_weights[(size_t)token * ACTIVE_EXPERTS + sg_lid];
    }
#        define GET_SCATTER_ROW(k_idx)    sub_group_broadcast(my_row, (k_idx))
#        define GET_SCATTER_WEIGHT(k_idx) sub_group_broadcast(my_weight, (k_idx))
#    else
#        define GET_SCATTER_ROW(k_idx)    (row_lut[(size_t)token * ACTIVE_EXPERTS + (k_idx)])
#        define GET_SCATTER_WEIGHT(k_idx) ((float)expert_weights[(size_t)token * ACTIVE_EXPERTS + (k_idx)])
#    endif

    __global half* out_row = output + (size_t)token * (size_t)HIDDEN_SIZE;
    const bool aligned16 = ((((ulong)input | (ulong)output) & 15ul) == 0ul);
    if (aligned16) {
        const uint sg_id = sub_group_broadcast((uint)get_sub_group_id(), 0);
#    if MAX_STEPS <= 4
        float4 acc[MAX_STEPS];
        unroll_for (uint s = 0; s < (uint)MAX_STEPS; ++s) {
            acc[s] = (float4)(0.0f);
        }

        unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int row = GET_SCATTER_ROW(k);
            if (row >= 0) {
                const float w = GET_SCATTER_WEIGHT(k);
                const __global half* in_row = input + (size_t)row * (size_t)HIDDEN_SIZE;
                unroll_for (uint s = 0; s < (uint)MAX_STEPS; ++s) {
                    const uint blk = sg_id + s * (uint)SCATTER_NUM_SGS;
                    if (blk < (uint)(HIDDEN_SIZE / 128)) {
                        const uint2 u2 = intel_sub_group_block_read2((const __global uint*)(in_row + blk * 128u));
                        acc[s] = fma(convert_float4(as_half4(u2)), (float4)(w), acc[s]);
                    }
                }
            }
        }

        unroll_for (uint s = 0; s < (uint)MAX_STEPS; ++s) {
            const uint blk = sg_id + s * (uint)SCATTER_NUM_SGS;
            if (blk < (uint)(HIDDEN_SIZE / 128)) {
                const uint2 out_u2 = as_uint2(convert_half4_rte(acc[s]));
                intel_sub_group_block_write2((__global uint*)(out_row + blk * 128u), out_u2);
            }
        }
#    else
        for (uint step_base = 0u; step_base < (uint)MAX_STEPS; step_base += 4u) {
            float4 acc[4];
            unroll_for (uint s = 0; s < 4u; ++s) {
                acc[s] = (float4)(0.0f);
            }
            unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int row = GET_SCATTER_ROW(k);
                if (row >= 0) {
                    const float w = GET_SCATTER_WEIGHT(k);
                    const __global half* in_row = input + (size_t)row * (size_t)HIDDEN_SIZE;
                    unroll_for (uint s = 0; s < 4u; ++s) {
                        const uint blk = sg_id + (step_base + s) * (uint)SCATTER_NUM_SGS;
                        if (blk < (uint)(HIDDEN_SIZE / 128)) {
                            const uint2 u2 = intel_sub_group_block_read2((const __global uint*)(in_row + blk * 128u));
                            acc[s] = fma(convert_float4(as_half4(u2)), (float4)(w), acc[s]);
                        }
                    }
                }
            }
            unroll_for (uint s = 0; s < 4u; ++s) {
                const uint blk = sg_id + (step_base + s) * (uint)SCATTER_NUM_SGS;
                if (blk < (uint)(HIDDEN_SIZE / 128)) {
                    const uint2 out_u2 = as_uint2(convert_half4_rte(acc[s]));
                    intel_sub_group_block_write2((__global uint*)(out_row + blk * 128u), out_u2);
                }
            }
        }
#    endif
    } else {
        for (uint col4 = tid; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)SCATTER_LWS) {
            float4 acc = (float4)(0.0f);
            for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int row = GET_SCATTER_ROW(k);
                if (row >= 0) {
                    const float w = GET_SCATTER_WEIGHT(k);
                    const half4 in_h4 = vload4((size_t)col4, input + (size_t)row * (size_t)HIDDEN_SIZE);
                    acc = fma(convert_float4(in_h4), (float4)(w), acc);
                }
            }
            vstore4(convert_half4_rte(acc), (size_t)col4, out_row);
        }
    }
#    undef GET_SCATTER_WEIGHT
#    undef GET_SCATTER_ROW
#elif defined(SCATTER_COALESCED_U2) && SCATTER_COALESCED_U2
    const uint tid = (uint)get_local_id(0);
#    if defined(SCATTER_SG_SIZE) && (ACTIVE_EXPERTS <= SCATTER_SG_SIZE)
    const uint sg_lid = get_sub_group_local_id();
    int my_row = -1;
    float my_weight = 0.0f;
    if (sg_lid < (uint)ACTIVE_EXPERTS) {
        my_row = row_lut[(size_t)token * ACTIVE_EXPERTS + sg_lid];
        my_weight = (float)expert_weights[(size_t)token * ACTIVE_EXPERTS + sg_lid];
    }
#    endif

#    if MAX_STEPS <= 4
    float4 acc[MAX_STEPS];
    unroll_for (uint s = 0; s < MAX_STEPS; ++s) {
        acc[s] = (float4)(0.0f);
    }

    for (uint k = 0; k < ACTIVE_EXPERTS; ++k) {
#        if defined(SCATTER_SG_SIZE) && (ACTIVE_EXPERTS <= SCATTER_SG_SIZE)
        const int row = sub_group_broadcast(my_row, k);
        if (row < 0) {
            continue;
        }
        const float w = sub_group_broadcast(my_weight, k);
#        else
        const int row = row_lut[(size_t)token * ACTIVE_EXPERTS + k];
        if (row < 0) {
            continue;
        }
        const float w = (float)expert_weights[(size_t)token * ACTIVE_EXPERTS + k];
#        endif
        const __global half* in_row = input + (size_t)row * (size_t)HIDDEN_SIZE;
        unroll_for (uint s = 0; s < MAX_STEPS; ++s) {
            const uint col4 = tid + s * (uint)SCATTER_LWS;
            if (col4 < (uint)(HIDDEN_SIZE / 4)) {
                const half4 in_h4 = vload4((size_t)col4, in_row);
                acc[s] = fma(convert_float4(in_h4), (float4)(w), acc[s]);
            }
        }
    }

    __global half* out_row = output + (size_t)token * (size_t)HIDDEN_SIZE;
    unroll_for (uint s = 0; s < MAX_STEPS; ++s) {
        const uint col4 = tid + s * (uint)SCATTER_LWS;
        if (col4 < (uint)(HIDDEN_SIZE / 4)) {
            vstore4(convert_half4_rte(acc[s]), (size_t)col4, out_row);
        }
    }
#    else
    __global half* out_row = output + (size_t)token * (size_t)HIDDEN_SIZE;
    for (uint step_base = 0; step_base < (uint)MAX_STEPS; step_base += 4u) {
        float4 acc[4];
        unroll_for (uint s = 0; s < 4u; ++s) {
            acc[s] = (float4)(0.0f);
        }
        for (uint k = 0; k < ACTIVE_EXPERTS; ++k) {
#        if defined(SCATTER_SG_SIZE) && (ACTIVE_EXPERTS <= SCATTER_SG_SIZE)
            const int row = sub_group_broadcast(my_row, k);
            if (row < 0) {
                continue;
            }
            const float w = sub_group_broadcast(my_weight, k);
#        else
            const int row = row_lut[(size_t)token * ACTIVE_EXPERTS + k];
            if (row < 0) {
                continue;
            }
            const float w = (float)expert_weights[(size_t)token * ACTIVE_EXPERTS + k];
#        endif
            const __global half* in_row = input + (size_t)row * (size_t)HIDDEN_SIZE;
            unroll_for (uint s = 0; s < 4u; ++s) {
                const uint col4 = tid + (step_base + s) * (uint)SCATTER_LWS;
                if (col4 < (uint)(HIDDEN_SIZE / 4)) {
                    const half4 in_h4 = vload4((size_t)col4, in_row);
                    acc[s] = fma(convert_float4(in_h4), (float4)(w), acc[s]);
                }
            }
        }
        unroll_for (uint s = 0; s < 4u; ++s) {
            const uint col4 = tid + (step_base + s) * (uint)SCATTER_LWS;
            if (col4 < (uint)(HIDDEN_SIZE / 4)) {
                vstore4(convert_half4_rte(acc[s]), (size_t)col4, out_row);
            }
        }
    }
#    endif
#else
    const size_t lane_base = (size_t)get_local_id(0) * (size_t)(VEC_BLK_SIZE * BATCHES_PER_THREAD);

    OUTPUT_VEC_TYPE acc[BATCHES_PER_THREAD];
    for (uint j = 0; j < BATCHES_PER_THREAD; j++) {
        acc[j] = TO_OUTPUT_TYPE(0);
    }

    for (uint k = 0; k < ACTIVE_EXPERTS; k++) {
#ifdef DATA_ROWS
        // Gather-8 indices: negative ones count from the end, out-of-range ones read zeros
        const long rows = DATA_ROWS;
        long idx = row_lut[(size_t)token * ACTIVE_EXPERTS + k];
        if (idx < 0)
            idx += rows;
        if (idx < 0 || idx >= rows)
            continue;
        const uint row = (uint)idx;
#else
        const int row = row_lut[(size_t)token * ACTIVE_EXPERTS + k];
        if (row < 0)
            continue;
#endif

        const INPUT1_TYPE expert_weight = expert_weights[(size_t)token * ACTIVE_EXPERTS + k];
        const size_t in_base = (size_t)row * (size_t)HIDDEN_SIZE + lane_base;

        for (uint j = 0; j < BATCHES_PER_THREAD; j++) {
            if (!IN_HIDDEN(lane_base + j * VEC_BLK_SIZE))
                break;
            INPUT_VEC_TYPE input_data = VLOAD(0, &input[in_base + (size_t)j * VEC_BLK_SIZE]);
            input_data *= expert_weight;
            acc[j] += input_data;
        }
    }

    const size_t out_base = (size_t)token * (size_t)HIDDEN_SIZE + lane_base;
    for (uint j = 0; j < BATCHES_PER_THREAD; j++) {
        if (!IN_HIDDEN(lane_base + j * VEC_BLK_SIZE))
            break;
        VSTORE(acc[j], 0, &output[out_base + (size_t)j * VEC_BLK_SIZE]);
    }
#endif
}
