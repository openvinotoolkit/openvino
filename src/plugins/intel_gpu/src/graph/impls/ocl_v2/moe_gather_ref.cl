// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"

#define VLOAD CAT(vload, VEC_BLK_SIZE)
#define VSTORE CAT(vstore, VEC_BLK_SIZE)

// vload/vstore only assume the alignment of one element. With ALIGNED_BUFFERS (input and output start at a multiple of
// the vector size) and rows of a multiple of VEC_BLK_SIZE elements, every block is aligned to its own size, and a vector
// pointer lets the compiler use full-width block accesses.
#if defined(ALIGNED_BUFFERS) && ALIGNED_BUFFERS && HIDDEN_SIZE % VEC_BLK_SIZE == 0
#    define VEC_TYPE CAT(INPUT0_TYPE, VEC_BLK_SIZE)
#    define COPY_BLOCK(src, dst) (*(__global VEC_TYPE*)(dst) = *(const __global VEC_TYPE*)(src))
#else
#    define COPY_BLOCK(src, dst) VSTORE(VLOAD(0, src), 0, dst)
#endif

#ifdef GATHER_SG_SIZE
__attribute__((intel_reqd_sub_group_size(GATHER_SG_SIZE)))
#endif
KERNEL(moe_gather_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* token_indices,
    __global OUTPUT_TYPE* output
)
{
    const uint token_group_id = (uint)get_group_id(0);
    const uint threads_index = (uint)get_local_id(0);

#if defined(MULTICAST_ROW_LUT_GATHER) && MULTICAST_ROW_LUT_GATHER
    // Token-centric multicast gather: token_indices holds row_lut[token * ACTIVE_EXPERTS + k].
    // Each WG reads input[token, :] ONCE from DRAM and writes it to all valid expert-sorted rows.
    const __global half* src_row = input + (size_t)token_group_id * (size_t)HIDDEN_SIZE;
#    if defined(GATHER_SG_SIZE) && (ACTIVE_EXPERTS <= GATHER_SG_SIZE)
    const uint sg_lid = get_sub_group_local_id();
    int my_dst_row = -1;
    if (sg_lid < (uint)ACTIVE_EXPERTS) {
        my_dst_row = (int)token_indices[(size_t)token_group_id * (size_t)ACTIVE_EXPERTS + sg_lid];
    }
#        define GET_MULTICAST_DST_ROW(k_idx) sub_group_broadcast(my_dst_row, (k_idx))
#    else
#        define GET_MULTICAST_DST_ROW(k_idx) ((int)token_indices[(size_t)token_group_id * (size_t)ACTIVE_EXPERTS + (k_idx)])
#    endif

#    if defined(GATHER_BLOCK_U4) && GATHER_BLOCK_U4
    const bool aligned16 = ((((ulong)input | (ulong)output) & 15ul) == 0ul);
    if (aligned16) {
        const uint sg_id = sub_group_broadcast((uint)get_sub_group_id(), 0);
        const uint col_off = sg_id * 256u;
        const uint4 v = intel_sub_group_block_read4((const __global uint*)(src_row + col_off));
#        if defined(GATHER_SG_SIZE) && (ACTIVE_EXPERTS <= GATHER_SG_SIZE)
        const bool all_valid = sub_group_all((sg_lid >= (uint)ACTIVE_EXPERTS) || (my_dst_row >= 0));
        if (all_valid) {
            unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int dst_idx = GET_MULTICAST_DST_ROW(k);
                __global half* dst_row = output + (size_t)dst_idx * (size_t)HIDDEN_SIZE;
                intel_sub_group_block_write4((__global uint*)(dst_row + col_off), v);
            }
        } else {
            __attribute__((opencl_unroll_hint(1)))
            for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int dst_idx = GET_MULTICAST_DST_ROW(k);
                if (dst_idx >= 0) {
                    __global half* dst_row = output + (size_t)dst_idx * (size_t)HIDDEN_SIZE;
                    intel_sub_group_block_write4((__global uint*)(dst_row + col_off), v);
                }
            }
        }
#        else
        unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int dst_idx = GET_MULTICAST_DST_ROW(k);
            if (dst_idx >= 0) {
                __global half* dst_row = output + (size_t)dst_idx * (size_t)HIDDEN_SIZE;
                intel_sub_group_block_write4((__global uint*)(dst_row + col_off), v);
            }
        }
#        endif
    } else {
        for (uint col4 = threads_index; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)GATHER_LWS) {
            const half4 v = vload4((size_t)col4, src_row);
            for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int dst_idx = GET_MULTICAST_DST_ROW(k);
                if (dst_idx >= 0) {
                    vstore4(v, (size_t)col4, output + (size_t)dst_idx * (size_t)HIDDEN_SIZE);
                }
            }
        }
    }
#    elif defined(GATHER_BLOCK_U2) && GATHER_BLOCK_U2
    const bool aligned16 = ((((ulong)input | (ulong)output) & 15ul) == 0ul);
    if (aligned16) {
        const uint sg_id = sub_group_broadcast((uint)get_sub_group_id(), 0);
#        if GATHER_STEPS <= 8
        uint2 buf[GATHER_STEPS];
        unroll_for (uint s = 0; s < (uint)GATHER_STEPS; ++s) {
            const uint blk = sg_id + s * (uint)GATHER_NUM_SGS;
            if (blk < (uint)(HIDDEN_SIZE / 128)) {
                buf[s] = intel_sub_group_block_read2((const __global uint*)(src_row + blk * 128u));
            }
        }
        unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int dst_idx = GET_MULTICAST_DST_ROW(k);
            if (dst_idx >= 0) {
                __global half* dst_row = output + (size_t)dst_idx * (size_t)HIDDEN_SIZE;
                unroll_for (uint s = 0; s < (uint)GATHER_STEPS; ++s) {
                    const uint blk = sg_id + s * (uint)GATHER_NUM_SGS;
                    if (blk < (uint)(HIDDEN_SIZE / 128)) {
                        intel_sub_group_block_write2((__global uint*)(dst_row + blk * 128u), buf[s]);
                    }
                }
            }
        }
#        else
        for (uint s_base = 0u; s_base < (uint)GATHER_STEPS; s_base += 4u) {
            uint2 buf[4];
            unroll_for (uint s = 0; s < 4u; ++s) {
                const uint blk = sg_id + (s_base + s) * (uint)GATHER_NUM_SGS;
                if (blk < (uint)(HIDDEN_SIZE / 128)) {
                    buf[s] = intel_sub_group_block_read2((const __global uint*)(src_row + blk * 128u));
                }
            }
            unroll_for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int dst_idx = GET_MULTICAST_DST_ROW(k);
                if (dst_idx >= 0) {
                    __global half* dst_row = output + (size_t)dst_idx * (size_t)HIDDEN_SIZE;
                    unroll_for (uint s = 0; s < 4u; ++s) {
                        const uint blk = sg_id + (s_base + s) * (uint)GATHER_NUM_SGS;
                        if (blk < (uint)(HIDDEN_SIZE / 128)) {
                            intel_sub_group_block_write2((__global uint*)(dst_row + blk * 128u), buf[s]);
                        }
                    }
                }
            }
        }
#        endif
    } else {
        for (uint col4 = threads_index; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)GATHER_LWS) {
            const half4 v = vload4((size_t)col4, src_row);
            for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
                const int dst_idx = GET_MULTICAST_DST_ROW(k);
                if (dst_idx >= 0) {
                    vstore4(v, (size_t)col4, output + (size_t)dst_idx * (size_t)HIDDEN_SIZE);
                }
            }
        }
    }
#    else
#        if GATHER_STEPS <= 8
    half4 buf[GATHER_STEPS];
    unroll_for (uint s = 0; s < (uint)GATHER_STEPS; ++s) {
        const uint col4 = threads_index + s * (uint)GATHER_LWS;
        if (col4 < (uint)(HIDDEN_SIZE / 4)) {
            buf[s] = vload4((size_t)col4, src_row);
        }
    }
    for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
        const int dst_idx = GET_MULTICAST_DST_ROW(k);
        if (dst_idx >= 0) {
            __global half* dst_row = output + (size_t)dst_idx * (size_t)HIDDEN_SIZE;
            unroll_for (uint s = 0; s < (uint)GATHER_STEPS; ++s) {
                const uint col4 = threads_index + s * (uint)GATHER_LWS;
                if (col4 < (uint)(HIDDEN_SIZE / 4)) {
                    vstore4(buf[s], (size_t)col4, dst_row);
                }
            }
        }
    }
#        else
    for (uint col4 = threads_index; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)GATHER_LWS) {
        const half4 v = vload4((size_t)col4, src_row);
        for (uint k = 0; k < (uint)ACTIVE_EXPERTS; ++k) {
            const int dst_idx = GET_MULTICAST_DST_ROW(k);
            if (dst_idx >= 0) {
                vstore4(v, (size_t)col4, output + (size_t)dst_idx * (size_t)HIDDEN_SIZE);
            }
        }
    }
#        endif
#    endif
#    undef GET_MULTICAST_DST_ROW
#else
    const INPUT1_TYPE raw_tok = token_indices[token_group_id];
#    if defined(ONEDNN_GROUPED_GEMM_USED) && ONEDNN_GROUPED_GEMM_USED
    if (raw_tok < 0) {
        return;
    }
#    endif

    const size_t src_base = (size_t)raw_tok * (size_t)HIDDEN_SIZE;
    const size_t dst_base = (size_t)token_group_id * (size_t)HIDDEN_SIZE;

#    if defined(GATHER_BLOCK_U2) && GATHER_BLOCK_U2
    const __global half* src_row = input + src_base;
    __global half* dst_row = output + dst_base;
    const bool aligned16 = ((((ulong)input | (ulong)output) & 15ul) == 0ul);
    if (aligned16) {
        const uint sg_id = sub_group_broadcast((uint)get_sub_group_id(), 0);
#        if GATHER_STEPS <= 8
        uint2 buf[GATHER_STEPS];
        unroll_for (uint s = 0; s < (uint)GATHER_STEPS; ++s) {
            const uint blk = sg_id + s * (uint)GATHER_NUM_SGS;
            if (blk < (uint)(HIDDEN_SIZE / 128)) {
                buf[s] = intel_sub_group_block_read2((const __global uint*)(src_row + blk * 128u));
            }
        }
        unroll_for (uint s = 0; s < (uint)GATHER_STEPS; ++s) {
            const uint blk = sg_id + s * (uint)GATHER_NUM_SGS;
            if (blk < (uint)(HIDDEN_SIZE / 128)) {
                intel_sub_group_block_write2((__global uint*)(dst_row + blk * 128u), buf[s]);
            }
        }
#        else
        for (uint blk = sg_id; blk < (uint)(HIDDEN_SIZE / 128); blk += (uint)GATHER_NUM_SGS) {
            const uint2 u2 = intel_sub_group_block_read2((const __global uint*)(src_row + blk * 128u));
            intel_sub_group_block_write2((__global uint*)(dst_row + blk * 128u), u2);
        }
#        endif
    } else {
        for (uint col4 = threads_index; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)GATHER_LWS) {
            vstore4(vload4((size_t)col4, src_row), (size_t)col4, dst_row);
        }
    }
#    elif defined(GATHER_COALESCED_U2) && GATHER_COALESCED_U2
    const __global half* src_row = input + src_base;
    __global half* dst_row = output + dst_base;
#        if GATHER_STEPS <= 8
    half4 buf[GATHER_STEPS];
    unroll_for (uint s = 0; s < GATHER_STEPS; ++s) {
        const uint col4 = threads_index + s * (uint)GATHER_LWS;
        if (col4 < (uint)(HIDDEN_SIZE / 4)) {
            buf[s] = vload4((size_t)col4, src_row);
        }
    }
    unroll_for (uint s = 0; s < GATHER_STEPS; ++s) {
        const uint col4 = threads_index + s * (uint)GATHER_LWS;
        if (col4 < (uint)(HIDDEN_SIZE / 4)) {
            vstore4(buf[s], (size_t)col4, dst_row);
        }
    }
#        else
    for (uint col4 = threads_index; col4 < (uint)(HIDDEN_SIZE / 4); col4 += (uint)GATHER_LWS) {
        vstore4(vload4((size_t)col4, src_row), (size_t)col4, dst_row);
    }
#        endif
#    else
    const size_t thread_offset = (size_t)threads_index * (size_t)(VEC_BLK_SIZE * BATCHES_PER_THREAD);
#        if UNALIGNED_ELEMENTS > 0
    if (threads_index == (uint)get_local_size(0) - 1u) {
        for (uint i = 0; i < UNALIGNED_ELEMENTS; i++) {
            output[dst_base + thread_offset + i] = input[src_base + thread_offset + i];
        }
    } else {
#        endif
        for (uint i = 0; i < BATCHES_PER_THREAD; i++) {
            const size_t elem_offset = thread_offset + (size_t)i * VEC_BLK_SIZE;
            COPY_BLOCK(&input[src_base + elem_offset], &output[dst_base + elem_offset]);
        }
#        if UNALIGNED_ELEMENTS > 0
    }
#        endif
#    endif
#endif
}
