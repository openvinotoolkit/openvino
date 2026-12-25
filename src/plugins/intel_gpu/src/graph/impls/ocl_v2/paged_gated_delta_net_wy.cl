// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// 2-Stage Fused Flash-Linear-Attention WY Chunked XMX Pipeline (BT = 32) for PagedGatedDeltaNet:
//   Stage 0 (pgdn_wy_prep):            Chunk-parallel Q/K L2-norm, pure-product Gamma, XMX QK^T & KK^T,
//                                      2-barrier block 2x2 (16x16) FP32 (I + L)^-1 solve, and coalesced SLM-staged
//                                      writes for W, U_corr (V-tile-major), K_norm (bkt VNNI), Q_gamma, and M_qk.
//   Stage 1 (pgdn_wy_state_out_fused): 4-V-tile cooperative SLM staging + fused single-pass recurrent state scan
//                                      and output projection on XMX DPAS (U = U_corr - S * W^T,
//                                      O = (S * Q_norm^T) * Gamma_init + U * M_qk^T with 64B coalesced output writes,
//                                      paged state snapshots, and S = gamma_all * S + U_tilde^T * K_norm).

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/sub_group_shuffle.cl"
#include "paged_gated_delta_net_type_utils.cl"

#if (SUBGROUP_SIZE != 16)
#    error "paged_gated_delta_net_wy requires SUBGROUP_SIZE == 16"
#endif
#if ((K_HEAD_DIM % 16) != 0) || (K_HEAD_DIM > 128) || ((V_HEAD_DIM % 16) != 0)
#    error "paged_gated_delta_net_wy requires K_HEAD_DIM <= 128 and K_HEAD_DIM, V_HEAD_DIM divisible by 16"
#endif

#define XMX_KT (K_HEAD_DIM / 16)
#define XMX_VT (V_HEAD_DIM / 16)

inline float FUNC(safe_rcp)(float m) {
    return (m > 1e-30f) ? (1.0f / m) : 0.0f;
}

inline float8 FUNC(reduce_max_f8)(float8 v) {
    return (float8)(sub_group_reduce_max(v.s0),
                    sub_group_reduce_max(v.s1),
                    sub_group_reduce_max(v.s2),
                    sub_group_reduce_max(v.s3),
                    sub_group_reduce_max(v.s4),
                    sub_group_reduce_max(v.s5),
                    sub_group_reduce_max(v.s6),
                    sub_group_reduce_max(v.s7));
}

inline float8 FUNC(safe_rcp_f8)(float8 m) {
    return select((float8)(0.0f), (float8)(1.0f) / m, isgreater(m, (float8)(1e-30f)));
}

inline void FUNC(xmx_pack_vnni_pair_slm)(__local uint* dst_vnni, uint packed_01, int n0, int n1, int lane) {
    const uint p = (uint)(lane & 7);
    const ushort2 ev = as_ushort2(intel_sub_group_shuffle(packed_01, 2u * p));
    const ushort2 od = as_ushort2(intel_sub_group_shuffle(packed_01, 2u * p + 1u));
    const ushort sel_ev = (lane < 8) ? ev.s0 : ev.s1;
    const ushort sel_od = (lane < 8) ? od.s0 : od.s1;
    const int n_out = (lane < 8) ? n0 : n1;
    dst_vnni[(int)p * 16 + n_out] = as_uint((ushort2)(sel_ev, sel_od));
}

inline void FUNC(slm_write_int8)(__local int* dst, int8 v, int lane) {
#if defined(cl_intel_subgroup_local_block_io)
    (void)lane;
    BLOCK_WRITEN_SLM(int, 8, dst, 0, v);
#else
    dst[0 * 16 + lane] = v.s0;
    dst[1 * 16 + lane] = v.s1;
    dst[2 * 16 + lane] = v.s2;
    dst[3 * 16 + lane] = v.s3;
    dst[4 * 16 + lane] = v.s4;
    dst[5 * 16 + lane] = v.s5;
    dst[6 * 16 + lane] = v.s6;
    dst[7 * 16 + lane] = v.s7;
#endif
}

inline void FUNC(wy_state_load)(const __global half* sp, float8* S) {
#if (XMX_KT == 8)
    const float8 r0 = convert_float8(BLOCK_READN(half, 8, sp, 0 * 128));
    const float8 r1 = convert_float8(BLOCK_READN(half, 8, sp, 1 * 128));
    const float8 r2 = convert_float8(BLOCK_READN(half, 8, sp, 2 * 128));
    const float8 r3 = convert_float8(BLOCK_READN(half, 8, sp, 3 * 128));
    const float8 r4 = convert_float8(BLOCK_READN(half, 8, sp, 4 * 128));
    const float8 r5 = convert_float8(BLOCK_READN(half, 8, sp, 5 * 128));
    const float8 r6 = convert_float8(BLOCK_READN(half, 8, sp, 6 * 128));
    const float8 r7 = convert_float8(BLOCK_READN(half, 8, sp, 7 * 128));
    S[0] = (float8)(r0.s0, r1.s0, r2.s0, r3.s0, r4.s0, r5.s0, r6.s0, r7.s0);
    S[1] = (float8)(r0.s1, r1.s1, r2.s1, r3.s1, r4.s1, r5.s1, r6.s1, r7.s1);
    S[2] = (float8)(r0.s2, r1.s2, r2.s2, r3.s2, r4.s2, r5.s2, r6.s2, r7.s2);
    S[3] = (float8)(r0.s3, r1.s3, r2.s3, r3.s3, r4.s3, r5.s3, r6.s3, r7.s3);
    S[4] = (float8)(r0.s4, r1.s4, r2.s4, r3.s4, r4.s4, r5.s4, r6.s4, r7.s4);
    S[5] = (float8)(r0.s5, r1.s5, r2.s5, r3.s5, r4.s5, r5.s5, r6.s5, r7.s5);
    S[6] = (float8)(r0.s6, r1.s6, r2.s6, r3.s6, r4.s6, r5.s6, r6.s6, r7.s6);
    S[7] = (float8)(r0.s7, r1.s7, r2.s7, r3.s7, r4.s7, r5.s7, r6.s7, r7.s7);
#elif (XMX_KT == 4)
    const float4 r0 = convert_float4(BLOCK_READN(half, 4, sp, 0 * 64));
    const float4 r1 = convert_float4(BLOCK_READN(half, 4, sp, 1 * 64));
    const float4 r2 = convert_float4(BLOCK_READN(half, 4, sp, 2 * 64));
    const float4 r3 = convert_float4(BLOCK_READN(half, 4, sp, 3 * 64));
    const float4 r4 = convert_float4(BLOCK_READN(half, 4, sp, 4 * 64));
    const float4 r5 = convert_float4(BLOCK_READN(half, 4, sp, 5 * 64));
    const float4 r6 = convert_float4(BLOCK_READN(half, 4, sp, 6 * 64));
    const float4 r7 = convert_float4(BLOCK_READN(half, 4, sp, 7 * 64));
    S[0] = (float8)(r0.s0, r1.s0, r2.s0, r3.s0, r4.s0, r5.s0, r6.s0, r7.s0);
    S[1] = (float8)(r0.s1, r1.s1, r2.s1, r3.s1, r4.s1, r5.s1, r6.s1, r7.s1);
    S[2] = (float8)(r0.s2, r1.s2, r2.s2, r3.s2, r4.s2, r5.s2, r6.s2, r7.s2);
    S[3] = (float8)(r0.s3, r1.s3, r2.s3, r3.s3, r4.s3, r5.s3, r6.s3, r7.s3);
#else
    unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
        const float s0 = convert_float(BLOCK_READN(half, 1, sp, 0 * K_HEAD_DIM + kt * 16));
        const float s1 = convert_float(BLOCK_READN(half, 1, sp, 1 * K_HEAD_DIM + kt * 16));
        const float s2 = convert_float(BLOCK_READN(half, 1, sp, 2 * K_HEAD_DIM + kt * 16));
        const float s3 = convert_float(BLOCK_READN(half, 1, sp, 3 * K_HEAD_DIM + kt * 16));
        const float s4 = convert_float(BLOCK_READN(half, 1, sp, 4 * K_HEAD_DIM + kt * 16));
        const float s5 = convert_float(BLOCK_READN(half, 1, sp, 5 * K_HEAD_DIM + kt * 16));
        const float s6 = convert_float(BLOCK_READN(half, 1, sp, 6 * K_HEAD_DIM + kt * 16));
        const float s7 = convert_float(BLOCK_READN(half, 1, sp, 7 * K_HEAD_DIM + kt * 16));
        S[kt] = (float8)(s0, s1, s2, s3, s4, s5, s6, s7);
    }
#endif
}

inline void FUNC(wy_state_store)(__global half* sp, const float8* S) {
#if (XMX_KT == 8)
    BLOCK_WRITEN(half, 8, sp, 0 * 128, convert_half8_rte((float8)(S[0].s0, S[1].s0, S[2].s0, S[3].s0, S[4].s0, S[5].s0, S[6].s0, S[7].s0)));
    BLOCK_WRITEN(half, 8, sp, 1 * 128, convert_half8_rte((float8)(S[0].s1, S[1].s1, S[2].s1, S[3].s1, S[4].s1, S[5].s1, S[6].s1, S[7].s1)));
    BLOCK_WRITEN(half, 8, sp, 2 * 128, convert_half8_rte((float8)(S[0].s2, S[1].s2, S[2].s2, S[3].s2, S[4].s2, S[5].s2, S[6].s2, S[7].s2)));
    BLOCK_WRITEN(half, 8, sp, 3 * 128, convert_half8_rte((float8)(S[0].s3, S[1].s3, S[2].s3, S[3].s3, S[4].s3, S[5].s3, S[6].s3, S[7].s3)));
    BLOCK_WRITEN(half, 8, sp, 4 * 128, convert_half8_rte((float8)(S[0].s4, S[1].s4, S[2].s4, S[3].s4, S[4].s4, S[5].s4, S[6].s4, S[7].s4)));
    BLOCK_WRITEN(half, 8, sp, 5 * 128, convert_half8_rte((float8)(S[0].s5, S[1].s5, S[2].s5, S[3].s5, S[4].s5, S[5].s5, S[6].s5, S[7].s5)));
    BLOCK_WRITEN(half, 8, sp, 6 * 128, convert_half8_rte((float8)(S[0].s6, S[1].s6, S[2].s6, S[3].s6, S[4].s6, S[5].s6, S[6].s6, S[7].s6)));
    BLOCK_WRITEN(half, 8, sp, 7 * 128, convert_half8_rte((float8)(S[0].s7, S[1].s7, S[2].s7, S[3].s7, S[4].s7, S[5].s7, S[6].s7, S[7].s7)));
#elif (XMX_KT == 4)
    BLOCK_WRITEN(half, 4, sp, 0 * 64, convert_half4_rte((float4)(S[0].s0, S[1].s0, S[2].s0, S[3].s0)));
    BLOCK_WRITEN(half, 4, sp, 1 * 64, convert_half4_rte((float4)(S[0].s1, S[1].s1, S[2].s1, S[3].s1)));
    BLOCK_WRITEN(half, 4, sp, 2 * 64, convert_half4_rte((float4)(S[0].s2, S[1].s2, S[2].s2, S[3].s2)));
    BLOCK_WRITEN(half, 4, sp, 3 * 64, convert_half4_rte((float4)(S[0].s3, S[1].s3, S[2].s3, S[3].s3)));
    BLOCK_WRITEN(half, 4, sp, 4 * 64, convert_half4_rte((float4)(S[0].s4, S[1].s4, S[2].s4, S[3].s4)));
    BLOCK_WRITEN(half, 4, sp, 5 * 64, convert_half4_rte((float4)(S[0].s5, S[1].s5, S[2].s5, S[3].s5)));
    BLOCK_WRITEN(half, 4, sp, 6 * 64, convert_half4_rte((float4)(S[0].s6, S[1].s6, S[2].s6, S[3].s6)));
    BLOCK_WRITEN(half, 4, sp, 7 * 64, convert_half4_rte((float4)(S[0].s7, S[1].s7, S[2].s7, S[3].s7)));
#else
    unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
        const half8 h8 = convert_half8_rte(S[kt]);
        BLOCK_WRITEN(half, 1, sp, 0 * K_HEAD_DIM + kt * 16, h8.s0);
        BLOCK_WRITEN(half, 1, sp, 1 * K_HEAD_DIM + kt * 16, h8.s1);
        BLOCK_WRITEN(half, 1, sp, 2 * K_HEAD_DIM + kt * 16, h8.s2);
        BLOCK_WRITEN(half, 1, sp, 3 * K_HEAD_DIM + kt * 16, h8.s3);
        BLOCK_WRITEN(half, 1, sp, 4 * K_HEAD_DIM + kt * 16, h8.s4);
        BLOCK_WRITEN(half, 1, sp, 5 * K_HEAD_DIM + kt * 16, h8.s5);
        BLOCK_WRITEN(half, 1, sp, 6 * K_HEAD_DIM + kt * 16, h8.s6);
        BLOCK_WRITEN(half, 1, sp, 7 * K_HEAD_DIM + kt * 16, h8.s7);
    }
#endif
}

#if (WY_STAGE == 0)

__attribute__((reqd_work_group_size(SUBGROUP_SIZE, 4, 1)))
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(pgdn_wy_prep)
(const __global half* query,
 const __global half* key,
 const __global half* value,
 const __global INPUT4_TYPE* gate,
 const __global INPUT5_TYPE* beta,
#if PGDN_FUSED_GATE
 const __global INPUT11_TYPE* gate_bias,
 const __global INPUT12_TYPE* gate_scale,
#endif
 const __global int* subsequence_begins,
 __global half* W_buf,
 __global half* U_buf,
 __global half* K_norm_buf,
 __global half* Q_gamma_buf,
 __global half* M_qk_buf,
 __global float* Gamma_buf,
 int query_head_offset,
 int key_head_offset,
 int value_head_offset,
 int q_token_stride,
 int q_head_stride,
 int k_token_stride,
 int k_head_stride,
 int v_token_stride,
 int v_head_stride,
 int g_token_stride,
 int g_offset,
 int b_token_stride,
 int b_offset,
 int scalar_meta_mask,
 int seq0_token_begin,
 int seq0_token_end) {
    __local float L_slm[32][33] __attribute__((aligned(16)));
    __local float T_inv[32][33] __attribute__((aligned(16)));
    __local uint b_vnni_slm[2][XMX_KT][8][16] __attribute__((aligned(16)));
    __local uint mqk_vnni_slm[4][8][16] __attribute__((aligned(16)));
    __local float g_val_s[32];
    __local float gamma_init_s[32];
    __local float beta_s[32];
    __local float w_scale_s[32];
    __local float tinv_scale_s[32];
    __local float u_scale_s[32];

    const int lane = (int)get_sub_group_local_id();
    const int sg_id = (int)get_sub_group_id();
    const int tid = sg_id * 16 + lane;
    const int h = (int)get_group_id(1);
    const int c = (int)get_group_id(2);

    const int token_begin = (scalar_meta_mask & 1) ? seq0_token_begin : subsequence_begins[0];
    const int token_end = (scalar_meta_mask & 1) ? seq0_token_end : subsequence_begins[1];
    const int seq_tokens = max(0, token_end - token_begin);
    const int active_chunks = (seq_tokens + 31) >> 5;
    if (c >= active_chunks) {
        return;
    }

    const int chunk_tok0 = token_begin + (c << 5);
    const int bt = min(32, token_end - chunk_tok0);
    const int group_size = V_HEAD_NUM / K_HEAD_NUM;
    const int hk = h / group_size;
    const long q_head_base = (long)(hk + query_head_offset) * q_head_stride;
    const long k_head_base = (long)(hk + key_head_offset) * k_head_stride;
    const long v_head_base = (long)(h + value_head_offset) * v_head_stride;
    const long ch_idx = (long)c * V_HEAD_NUM + h;
    const long kh_idx = (long)c * K_HEAD_NUM + hk;
    __global float* gamma_ptr = Gamma_buf + ch_idx * WY_GAMMA_STRIDE;

    // Step 1: Load gate & beta for t = 0..31 and compute pure-product Gamma factors in FP32.
    if (tid < 32) {
        // Past the end of the chunk the decay is 1 and beta is 0
        g_val_s[tid] = (tid < bt) ? exp(PGDN_GATE_VAL(gate[(long)(chunk_tok0 + tid) * g_token_stride + g_offset + h], h)) : 1.0f;
        beta_s[tid] = (tid < bt) ? PGDN_BETA_VAL(beta[(long)(chunk_tok0 + tid) * b_token_stride + b_offset + h]) : 0.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 32) {
        const int j = tid;
        for (int t = 0; t < j; ++t) {
            L_slm[t][j] = 0.0f;
        }
        L_slm[j][j] = 1.0f;
        float prod_end = 1.0f;
        for (int t = j + 1; t < 32; ++t) {
            prod_end *= g_val_s[t];
            L_slm[t][j] = prod_end;
        }

        float p_init = 1.0f;
        for (int m = 0; m <= j; ++m) {
            p_init *= g_val_s[m];
        }
        gamma_init_s[j] = p_init;

        gamma_ptr[j] = prod_end;
        gamma_ptr[32 + j] = g_val_s[j];
        gamma_ptr[64 + j] = p_init;
        if (j == 31) {
            gamma_ptr[160] = p_init;
            gamma_ptr[161] = (float)bt;
        }
    }

    // Step 2: Cooperatively load 32 tokens of Q and K (8 tokens per subgroup), L2-normalize in FP32,
    // keep normalized FP16 rows in registers, and stage VNNI K^T in SLM (sharing the barrier with Step 1b).
    __global uint* kn_u32 = (__global uint*)K_norm_buf;
    __global uint* qg_u32 = (__global uint*)Q_gamma_buf;
    __global uint* mqk_u32 = (__global uint*)M_qk_buf;
    __global uint* w_u32 = (__global uint*)W_buf;

    // Steps 2 & 3 scoped so a_q_row and a_k_row live ranges end completely before Step 4 (T_inv).
    {
        const float scale_factor = SCALE_FACTOR;
        const int col_half = sg_id >> 1;
        const int n_base = (sg_id & 1) * 8;

        short a_k_row[8][XMX_KT];
        short a_q_row[8][XMX_KT];

        unroll_for(int u = 0; u < 4; ++u) {
            const int m0 = 2 * u;
            const int m1 = m0 + 1;
            const int t0 = sg_id * 8 + m0;
            const int t1 = sg_id * 8 + m1;

            float q0_reg[XMX_KT];
            float k0_reg[XMX_KT];
            float q1_reg[XMX_KT];
            float k1_reg[XMX_KT];

            if (t0 < bt) {
                const __global half* qt0 = query + (long)(chunk_tok0 + t0) * q_token_stride + q_head_base;
                const __global half* kt0 = key + (long)(chunk_tok0 + t0) * k_token_stride + k_head_base;
                float qs0 = 0.0f;
                float ks0 = 0.0f;
#if (XMX_KT == 8)
                const float8 qv8 = convert_float8(BLOCK_READN(half, 8, qt0, 0));
                const float8 kv8 = convert_float8(BLOCK_READN(half, 8, kt0, 0));
                q0_reg[0] = qv8.s0; q0_reg[1] = qv8.s1; q0_reg[2] = qv8.s2; q0_reg[3] = qv8.s3;
                q0_reg[4] = qv8.s4; q0_reg[5] = qv8.s5; q0_reg[6] = qv8.s6; q0_reg[7] = qv8.s7;
                k0_reg[0] = kv8.s0; k0_reg[1] = kv8.s1; k0_reg[2] = kv8.s2; k0_reg[3] = kv8.s3;
                k0_reg[4] = kv8.s4; k0_reg[5] = kv8.s5; k0_reg[6] = kv8.s6; k0_reg[7] = kv8.s7;
                unroll_for(int kt = 0; kt < 8; ++kt) {
                    qs0 = fma(q0_reg[kt], q0_reg[kt], qs0);
                    ks0 = fma(k0_reg[kt], k0_reg[kt], ks0);
                }
#elif (XMX_KT == 4)
                const float4 qv4 = convert_float4(BLOCK_READN(half, 4, qt0, 0));
                const float4 kv4 = convert_float4(BLOCK_READN(half, 4, kt0, 0));
                q0_reg[0] = qv4.s0; q0_reg[1] = qv4.s1; q0_reg[2] = qv4.s2; q0_reg[3] = qv4.s3;
                k0_reg[0] = kv4.s0; k0_reg[1] = kv4.s1; k0_reg[2] = kv4.s2; k0_reg[3] = kv4.s3;
                unroll_for(int kt = 0; kt < 4; ++kt) {
                    qs0 = fma(q0_reg[kt], q0_reg[kt], qs0);
                    ks0 = fma(k0_reg[kt], k0_reg[kt], ks0);
                }
#else
                unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                    const float qv = convert_float(BLOCK_READN(half, 1, qt0, kt * 16));
                    const float kv = convert_float(BLOCK_READN(half, 1, kt0, kt * 16));
                    q0_reg[kt] = qv;
                    k0_reg[kt] = kv;
                    qs0 = fma(qv, qv, qs0);
                    ks0 = fma(kv, kv, ks0);
                }
#endif
#if FUSE_QK_L2NORM
                const float q0_scale = rsqrt(sub_group_reduce_add(qs0) + Q_L2_NORM_EPS) * scale_factor;
                const float k0_scale = rsqrt(sub_group_reduce_add(ks0) + K_L2_NORM_EPS);
#else
                const float q0_scale = scale_factor;
                const float k0_scale = 1.0f;
#endif
                unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                    q0_reg[kt] *= q0_scale;
                    k0_reg[kt] *= k0_scale;
                }
            } else {
                unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                    q0_reg[kt] = 0.0f;
                    k0_reg[kt] = 0.0f;
                }
            }

            if (t1 < bt) {
                const __global half* qt1 = query + (long)(chunk_tok0 + t1) * q_token_stride + q_head_base;
                const __global half* kt1 = key + (long)(chunk_tok0 + t1) * k_token_stride + k_head_base;
                float qs1 = 0.0f;
                float ks1 = 0.0f;
#if (XMX_KT == 8)
                const float8 qv8 = convert_float8(BLOCK_READN(half, 8, qt1, 0));
                const float8 kv8 = convert_float8(BLOCK_READN(half, 8, kt1, 0));
                q1_reg[0] = qv8.s0; q1_reg[1] = qv8.s1; q1_reg[2] = qv8.s2; q1_reg[3] = qv8.s3;
                q1_reg[4] = qv8.s4; q1_reg[5] = qv8.s5; q1_reg[6] = qv8.s6; q1_reg[7] = qv8.s7;
                k1_reg[0] = kv8.s0; k1_reg[1] = kv8.s1; k1_reg[2] = kv8.s2; k1_reg[3] = kv8.s3;
                k1_reg[4] = kv8.s4; k1_reg[5] = kv8.s5; k1_reg[6] = kv8.s6; k1_reg[7] = kv8.s7;
                unroll_for(int kt = 0; kt < 8; ++kt) {
                    qs1 = fma(q1_reg[kt], q1_reg[kt], qs1);
                    ks1 = fma(k1_reg[kt], k1_reg[kt], ks1);
                }
#elif (XMX_KT == 4)
                const float4 qv4 = convert_float4(BLOCK_READN(half, 4, qt1, 0));
                const float4 kv4 = convert_float4(BLOCK_READN(half, 4, kt1, 0));
                q1_reg[0] = qv4.s0; q1_reg[1] = qv4.s1; q1_reg[2] = qv4.s2; q1_reg[3] = qv4.s3;
                k1_reg[0] = kv4.s0; k1_reg[1] = kv4.s1; k1_reg[2] = kv4.s2; k1_reg[3] = kv4.s3;
                unroll_for(int kt = 0; kt < 4; ++kt) {
                    qs1 = fma(q1_reg[kt], q1_reg[kt], qs1);
                    ks1 = fma(k1_reg[kt], k1_reg[kt], ks1);
                }
#else
                unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                    const float qv = convert_float(BLOCK_READN(half, 1, qt1, kt * 16));
                    const float kv = convert_float(BLOCK_READN(half, 1, kt1, kt * 16));
                    q1_reg[kt] = qv;
                    k1_reg[kt] = kv;
                    qs1 = fma(qv, qv, qs1);
                    ks1 = fma(kv, kv, ks1);
                }
#endif
#if FUSE_QK_L2NORM
                const float q1_scale = rsqrt(sub_group_reduce_add(qs1) + Q_L2_NORM_EPS) * scale_factor;
                const float k1_scale = rsqrt(sub_group_reduce_add(ks1) + K_L2_NORM_EPS);
#else
                const float q1_scale = scale_factor;
                const float k1_scale = 1.0f;
#endif
                unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                    q1_reg[kt] *= q1_scale;
                    k1_reg[kt] *= k1_scale;
                }
            } else {
                unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                    q1_reg[kt] = 0.0f;
                    k1_reg[kt] = 0.0f;
                }
            }

            unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                const half k0_h = convert_half_rte(k0_reg[kt]);
                const half k1_h = convert_half_rte(k1_reg[kt]);
                const half q0_h = convert_half_rte(q0_reg[kt]);
                const half q1_h = convert_half_rte(q1_reg[kt]);

                a_k_row[m0][kt] = as_short(k0_h);
                a_k_row[m1][kt] = as_short(k1_h);
                a_q_row[m0][kt] = as_short(q0_h);
                a_q_row[m1][kt] = as_short(q1_h);

                const uint k01_u32 = as_uint((half2)(k0_h, k1_h));
                FUNC_CALL(xmx_pack_vnni_pair_slm)(&b_vnni_slm[col_half][kt][0][0], k01_u32, n_base + m0, n_base + m1, lane);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Step 3: Compute [32, 32] K * K^T and Q * K^T on XMX DPAS (8 rows per subgroup) and stage M_qk VNNI in SLM.
        float8 dot_kk0 = (float8)(0.0f);
        float8 dot_qk0 = (float8)(0.0f);
        float8 dot_kk1 = (float8)(0.0f);
        float8 dot_qk1 = (float8)(0.0f);
        unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
            const short8 ak = (short8)(a_k_row[0][kt], a_k_row[1][kt], a_k_row[2][kt], a_k_row[3][kt],
                                       a_k_row[4][kt], a_k_row[5][kt], a_k_row[6][kt], a_k_row[7][kt]);
            const short8 aq = (short8)(a_q_row[0][kt], a_q_row[1][kt], a_q_row[2][kt], a_q_row[3][kt],
                                       a_q_row[4][kt], a_q_row[5][kt], a_q_row[6][kt], a_q_row[7][kt]);
            const int8 bk0 = BLOCK_READN_SLM(int, 8, &b_vnni_slm[0][kt][0][0], 0);
            dot_kk0 = intel_sub_group_f16_f16_matrix_mad_k16(ak, bk0, dot_kk0);
            dot_qk0 = intel_sub_group_f16_f16_matrix_mad_k16(aq, bk0, dot_qk0);
            if (sg_id >= 2) {
                const int8 bk1 = BLOCK_READN_SLM(int, 8, &b_vnni_slm[1][kt][0][0], 0);
                dot_kk1 = intel_sub_group_f16_f16_matrix_mad_k16(ak, bk1, dot_kk1);
                dot_qk1 = intel_sub_group_f16_f16_matrix_mad_k16(aq, bk1, dot_qk1);
            }
        }

        const float kk0_arr[8] = {dot_kk0.s0, dot_kk0.s1, dot_kk0.s2, dot_kk0.s3, dot_kk0.s4, dot_kk0.s5, dot_kk0.s6, dot_kk0.s7};
        const float qk0_arr[8] = {dot_qk0.s0, dot_qk0.s1, dot_qk0.s2, dot_qk0.s3, dot_qk0.s4, dot_qk0.s5, dot_qk0.s6, dot_qk0.s7};
        const float kk1_arr[8] = {dot_kk1.s0, dot_kk1.s1, dot_kk1.s2, dot_kk1.s3, dot_kk1.s4, dot_kk1.s5, dot_kk1.s6, dot_kk1.s7};
        const float qk1_arr[8] = {dot_qk1.s0, dot_qk1.s1, dot_qk1.s2, dot_qk1.s3, dot_qk1.s4, dot_qk1.s5, dot_qk1.s6, dot_qk1.s7};

        unroll_for(int u = 0; u < 4; ++u) {
            const int m0 = 2 * u;
            const int m1 = m0 + 1;
            const int t0 = sg_id * 8 + m0;
            const int t1 = sg_id * 8 + m1;

            const float g0_0 = L_slm[t0][lane];
            const float g0_1 = L_slm[t0][16 + lane];
            const float beta0 = beta_s[t0];
            const float mqk0_0 = (lane <= t0 && t0 < bt) ? (g0_0 * qk0_arr[m0]) : 0.0f;
            const float mqk0_1 = (16 + lane <= t0 && t0 < bt) ? (g0_1 * qk1_arr[m0]) : 0.0f;
            L_slm[t0][lane] = (lane < t0 && t0 < bt) ? (beta0 * g0_0 * kk0_arr[m0]) : 0.0f;
            L_slm[t0][16 + lane] = (16 + lane < t0 && t0 < bt) ? (beta0 * g0_1 * kk1_arr[m0]) : 0.0f;
            const float m_scale0 = sub_group_reduce_max(fmax(fabs(mqk0_0), fabs(mqk0_1)));
            const float inv_m_scale0 = FUNC_CALL(safe_rcp)(m_scale0);
            if (lane == 0) {
                gamma_ptr[128 + t0] = m_scale0;
            }

            const float g1_0 = L_slm[t1][lane];
            const float g1_1 = L_slm[t1][16 + lane];
            const float beta1 = beta_s[t1];
            const float mqk1_0 = (lane <= t1 && t1 < bt) ? (g1_0 * qk0_arr[m1]) : 0.0f;
            const float mqk1_1 = (16 + lane <= t1 && t1 < bt) ? (g1_1 * qk1_arr[m1]) : 0.0f;
            L_slm[t1][lane] = (lane < t1 && t1 < bt) ? (beta1 * g1_0 * kk0_arr[m1]) : 0.0f;
            L_slm[t1][16 + lane] = (16 + lane < t1 && t1 < bt) ? (beta1 * g1_1 * kk1_arr[m1]) : 0.0f;
            const float m_scale1 = sub_group_reduce_max(fmax(fabs(mqk1_0), fabs(mqk1_1)));
            const float inv_m_scale1 = FUNC_CALL(safe_rcp)(m_scale1);
            if (lane == 0) {
                gamma_ptr[128 + t1] = m_scale1;
            }

            const uint packed_j0 = as_uint((half2)(convert_half_rte(mqk0_0 * inv_m_scale0), convert_half_rte(mqk1_0 * inv_m_scale1)));
            const uint packed_j1 = as_uint((half2)(convert_half_rte(mqk0_1 * inv_m_scale0), convert_half_rte(mqk1_1 * inv_m_scale1)));
            FUNC_CALL(xmx_pack_vnni_pair_slm)(&mqk_vnni_slm[col_half * 2 + 0][0][0], packed_j0, n_base + m0, n_base + m1, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(&mqk_vnni_slm[col_half * 2 + 1][0][0], packed_j1, n_base + m0, n_base + m1, lane);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Flush M_qk_buf, pack & flush Q_gamma_buf, and stage bkt-formatted K_norm into b_vnni_slm
        // so both a_q_row and a_k_row are completely dead before Step 4 (T_inv).
        if (sg_id != 1) {
            const uint8 mqk_v = BLOCK_READN_SLM(uint, 8, &mqk_vnni_slm[sg_id][0][0], 0);
            BLOCK_WRITEN(uint, 8, mqk_u32, (ch_idx * 4 + sg_id) * 128, mqk_v);
        }

        unroll_for(int u = 0; u < 4; ++u) {
            const int m0 = 2 * u;
            const int m1 = m0 + 1;
            unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                const uint q01_u32 = as_uint((short2)(a_q_row[m0][kt], a_q_row[m1][kt]));
                FUNC_CALL(xmx_pack_vnni_pair_slm)(&b_vnni_slm[col_half][kt][0][0], q01_u32, n_base + m0, n_base + m1, lane);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int blk = sg_id; blk < 2 * XMX_KT; blk += 4) {
            const int kt = blk >> 1;
            const int ch = blk & 1;
            const uint8 qv = BLOCK_READN_SLM(uint, 8, &b_vnni_slm[ch][kt][0][0], 0);
            BLOCK_WRITEN(uint, 8, qg_u32, (ch_idx * 2 * XMX_KT + blk) * 128, qv);
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        {
            __local uint* kbkt_slm = &b_vnni_slm[0][0][0][0];
            unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                unroll_for(int u = 0; u < 4; ++u) {
                    const int m0 = 2 * u;
                    const int m1 = m0 + 1;
                    kbkt_slm[kt * 256 + (sg_id * 4 + u) * 16 + lane] = as_uint((short2)(a_k_row[m0][kt], a_k_row[m1][kt]));
                }
            }
        }
    }

    // Step 4: Block 2x2 (16x16) unit lower-triangular inversion of (I + L)^-1 in FP32.
    if (sg_id < 2) {
        const int blk_off = sg_id * 16;
        float t_col[16];
        unroll_for(int r = 0; r < 16; ++r) {
            float sum = 0.0f;
            unroll_for(int m = 0; m < r; ++m) {
                sum = fma(L_slm[blk_off + r][blk_off + m], t_col[m], sum);
            }
            const float val = (r < lane) ? 0.0f : ((r == lane) ? 1.0f : -sum);
            t_col[r] = val;
            T_inv[blk_off + r][blk_off + lane] = val;
            if (sg_id == 0) {
                T_inv[r][16 + lane] = 0.0f;
            }
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    unroll_for(int r = 0; r < 4; ++r) {
        const int i = sg_id * 4 + r;
        float p_val = 0.0f;
        for (int k = 0; k <= i; ++k) {
            p_val = fma(T_inv[16 + i][16 + k], L_slm[16 + k][lane], p_val);
        }
        float t10_val = 0.0f;
        unroll_for(int k = 0; k < 16; ++k) {
            const float p_k = intel_sub_group_shuffle(p_val, (uint)k);
            t10_val = fma(p_k, T_inv[k][lane], t10_val);
        }
        T_inv[16 + i][lane] = -t10_val;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid < 32) {
        float w_max = 0.0f;
        float u_max = 0.0f;
        if (tid < bt) {
            for (int j = 0; j <= tid; ++j) {
                const float tinv_tj = T_inv[tid][j];
                u_max = fmax(u_max, fabs(tinv_tj));
                w_max = fmax(w_max, fabs(tinv_tj * beta_s[j] * gamma_init_s[j]));
            }
        }
        w_scale_s[tid] = FUNC_CALL(safe_rcp)(w_max);
        tinv_scale_s[tid] = FUNC_CALL(safe_rcp)(u_max);
        u_scale_s[tid] = u_max;
        gamma_ptr[96 + tid] = w_max;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 5a: Multiply W = T_inv * K_beta ([32, 32] x [32, K_HEAD_DIM]) on XMX DPAS across 4 subgroups,
    // flushing deduplicated GQA K_norm_buf (bkt VNNI) and W_buf via coalesced 512B BLOCK_WRITEN.
    {
        const float bg0 = beta_s[lane] * gamma_init_s[lane];
        const float bg1 = beta_s[16 + lane] * gamma_init_s[16 + lane];

#define BUILD_AW_TILE(dst, rb_idx, col_off, bg_val)                                                                    \
    const short8 dst = (short8)(                                                                                       \
        as_short(convert_half_rte(((rb_idx) * 8 + 0 < bt) ? (T_inv[(rb_idx) * 8 + 0][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 0]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 1 < bt) ? (T_inv[(rb_idx) * 8 + 1][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 1]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 2 < bt) ? (T_inv[(rb_idx) * 8 + 2][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 2]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 3 < bt) ? (T_inv[(rb_idx) * 8 + 3][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 3]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 4 < bt) ? (T_inv[(rb_idx) * 8 + 4][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 4]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 5 < bt) ? (T_inv[(rb_idx) * 8 + 5][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 5]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 6 < bt) ? (T_inv[(rb_idx) * 8 + 6][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 6]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 7 < bt) ? (T_inv[(rb_idx) * 8 + 7][(col_off) + lane] * (bg_val) * w_scale_s[(rb_idx) * 8 + 7]) : 0.0f)))

        BUILD_AW_TILE(aw_00, 0, 0, bg0);
        BUILD_AW_TILE(aw_10, 1, 0, bg0);
        BUILD_AW_TILE(aw_20, 2, 0, bg0);
        BUILD_AW_TILE(aw_21, 2, 16, bg1);
        BUILD_AW_TILE(aw_30, 3, 0, bg0);
        BUILD_AW_TILE(aw_31, 3, 16, bg1);
#undef BUILD_AW_TILE

        const __local int* kbkt_slm_i32 = (const __local int*)&b_vnni_slm[0][0][0][0];
        __local uint* w_pack_slm = &mqk_vnni_slm[sg_id][0][0];

        for (int kt = sg_id; kt < XMX_KT; kt += 4) {
            const int8 bk0 = BLOCK_READN_SLM(int, 8, kbkt_slm_i32, kt * 256 + 0);
            const int8 bk1 = BLOCK_READN_SLM(int, 8, kbkt_slm_i32, kt * 256 + 128);
            if ((h % group_size) == 0) {
                BLOCK_WRITEN(int, 8, (__global int*)kn_u32, (kh_idx * XMX_KT + kt) * 256 + 0, bk0);
                BLOCK_WRITEN(int, 8, (__global int*)kn_u32, (kh_idx * XMX_KT + kt) * 256 + 128, bk1);
            }

            const float8 w0 = intel_sub_group_f16_f16_matrix_mad_k16(aw_00, bk0, (float8)(0.0f));
            const float8 w1 = intel_sub_group_f16_f16_matrix_mad_k16(aw_10, bk0, (float8)(0.0f));
            const float8 w2 = intel_sub_group_f16_f16_matrix_mad_k16(
                aw_21, bk1, intel_sub_group_f16_f16_matrix_mad_k16(aw_20, bk0, (float8)(0.0f)));
            const float8 w3 = intel_sub_group_f16_f16_matrix_mad_k16(
                aw_31, bk1, intel_sub_group_f16_f16_matrix_mad_k16(aw_30, bk0, (float8)(0.0f)));

            const half8 wh0 = convert_half8_rte(w0);
            const half8 wh1 = convert_half8_rte(w1);
            const half8 wh2 = convert_half8_rte(w2);
            const half8 wh3 = convert_half8_rte(w3);

            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh0.s0, wh0.s1)), 0, 1, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh0.s2, wh0.s3)), 2, 3, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh0.s4, wh0.s5)), 4, 5, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh0.s6, wh0.s7)), 6, 7, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh1.s0, wh1.s1)), 8, 9, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh1.s2, wh1.s3)), 10, 11, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh1.s4, wh1.s5)), 12, 13, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh1.s6, wh1.s7)), 14, 15, lane);
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            BLOCK_WRITEN(uint, 8, w_u32, ((ch_idx * XMX_KT + kt) * 2 + 0) * 128, BLOCK_READN_SLM(uint, 8, w_pack_slm, 0));
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);

            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh2.s0, wh2.s1)), 0, 1, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh2.s2, wh2.s3)), 2, 3, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh2.s4, wh2.s5)), 4, 5, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh2.s6, wh2.s7)), 6, 7, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh3.s0, wh3.s1)), 8, 9, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh3.s2, wh3.s3)), 10, 11, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh3.s4, wh3.s5)), 12, 13, lane);
            FUNC_CALL(xmx_pack_vnni_pair_slm)(w_pack_slm, as_uint((half2)(wh3.s6, wh3.s7)), 14, 15, lane);
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            BLOCK_WRITEN(uint, 8, w_u32, ((ch_idx * XMX_KT + kt) * 2 + 1) * 128, BLOCK_READN_SLM(uint, 8, w_pack_slm, 0));
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
    }

    // Step 5b: Multiply U_corr = T_inv * V_beta ([32, 32] x [32, V_HEAD_DIM]) on XMX DPAS across 4 subgroups,
    // computed in two 16-row halves to keep peak GRFs <= 192, staging V-tile-major in SLM for coalesced BLOCK_WRITEN.
    {
#define BUILD_AU_TILE(dst, rb_idx, col_off)                                                                            \
    const short8 dst = (short8)(                                                                                       \
        as_short(convert_half_rte(((rb_idx) * 8 + 0 < bt) ? (T_inv[(rb_idx) * 8 + 0][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 0]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 1 < bt) ? (T_inv[(rb_idx) * 8 + 1][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 1]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 2 < bt) ? (T_inv[(rb_idx) * 8 + 2][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 2]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 3 < bt) ? (T_inv[(rb_idx) * 8 + 3][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 3]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 4 < bt) ? (T_inv[(rb_idx) * 8 + 4][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 4]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 5 < bt) ? (T_inv[(rb_idx) * 8 + 5][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 5]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 6 < bt) ? (T_inv[(rb_idx) * 8 + 6][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 6]) : 0.0f)), \
        as_short(convert_half_rte(((rb_idx) * 8 + 7 < bt) ? (T_inv[(rb_idx) * 8 + 7][(col_off) + lane] * tinv_scale_s[(rb_idx) * 8 + 7]) : 0.0f)))

        BUILD_AU_TILE(au_00, 0, 0);
        BUILD_AU_TILE(au_10, 1, 0);
        BUILD_AU_TILE(au_20, 2, 0);
        BUILD_AU_TILE(au_21, 2, 16);
        BUILD_AU_TILE(au_30, 3, 0);
        BUILD_AU_TILE(au_31, 3, 16);
#undef BUILD_AU_TILE

        __local uint* u_pack_slm_u32 = ((__local uint*)&L_slm[0][0]) + sg_id * 256;
        __local const half* u_pack_slm_h = (__local const half*)u_pack_slm_u32;
        const int v_sub = lane >> 3;
        const int m_idx = lane & 7;

#define STAGE_U_PAIR(half_blk, p_idx, t0_idx, v0_comp, t1_idx, v1_comp, v_scale)                                      \
    u_pack_slm_u32[((v_sub * 2 + (half_blk)) * 8 + m_idx) * 8 + (p_idx)] = as_uint((half2)(                           \
        ((t0_idx) < bt) ? convert_half_rte((v0_comp) * (u_scale_s[(t0_idx)] * (v_scale))) : 0.0h,                     \
        ((t1_idx) < bt) ? convert_half_rte((v1_comp) * (u_scale_s[(t1_idx)] * (v_scale))) : 0.0h))

        for (int vt = sg_id; vt < XMX_VT; vt += 4) {
            float8 u2_lo = (float8)(0.0f);
            float8 u3_lo = (float8)(0.0f);

            // Lower 16 rows (j = 0..15): compute & immediately stage rows 0..15, accumulate lower contribution to rows 16..31.
            {
                float vb_lo[16];
                float vb0_max = 0.0f;
                unroll_for(int j = 0; j < 16; ++j) {
                    const float vv =
                        (j < bt) ? convert_float(BLOCK_READN(half, 1, value + (long)(chunk_tok0 + j) * v_token_stride + v_head_base, vt * 16))
                                 : 0.0f;
                    const float vbj = beta_s[j] * vv;
                    vb_lo[j] = vbj;
                    vb0_max = fmax(vb0_max, fabs(vbj));
                }
                const float inv_vb0_max = FUNC_CALL(safe_rcp)(vb0_max);

                const int8 bv0 = (int8)(
                    as_int((half2)(convert_half_rte(vb_lo[0] * inv_vb0_max), convert_half_rte(vb_lo[1] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[2] * inv_vb0_max), convert_half_rte(vb_lo[3] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[4] * inv_vb0_max), convert_half_rte(vb_lo[5] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[6] * inv_vb0_max), convert_half_rte(vb_lo[7] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[8] * inv_vb0_max), convert_half_rte(vb_lo[9] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[10] * inv_vb0_max), convert_half_rte(vb_lo[11] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[12] * inv_vb0_max), convert_half_rte(vb_lo[13] * inv_vb0_max))),
                    as_int((half2)(convert_half_rte(vb_lo[14] * inv_vb0_max), convert_half_rte(vb_lo[15] * inv_vb0_max))));

                const float8 u0_rb = intel_sub_group_f16_f16_matrix_mad_k16(au_00, bv0, (float8)(0.0f));
                STAGE_U_PAIR(0, 0, 0, u0_rb.s0, 1, u0_rb.s1, vb0_max);
                STAGE_U_PAIR(0, 1, 2, u0_rb.s2, 3, u0_rb.s3, vb0_max);
                STAGE_U_PAIR(0, 2, 4, u0_rb.s4, 5, u0_rb.s5, vb0_max);
                STAGE_U_PAIR(0, 3, 6, u0_rb.s6, 7, u0_rb.s7, vb0_max);

                const float8 u1_rb = intel_sub_group_f16_f16_matrix_mad_k16(au_10, bv0, (float8)(0.0f));
                STAGE_U_PAIR(0, 4, 8, u1_rb.s0, 9, u1_rb.s1, vb0_max);
                STAGE_U_PAIR(0, 5, 10, u1_rb.s2, 11, u1_rb.s3, vb0_max);
                STAGE_U_PAIR(0, 6, 12, u1_rb.s4, 13, u1_rb.s5, vb0_max);
                STAGE_U_PAIR(0, 7, 14, u1_rb.s6, 15, u1_rb.s7, vb0_max);

                if (bt > 16) {
                    u2_lo = intel_sub_group_f16_f16_matrix_mad_k16(au_20, bv0, (float8)(0.0f)) * vb0_max;
                    u3_lo = intel_sub_group_f16_f16_matrix_mad_k16(au_30, bv0, (float8)(0.0f)) * vb0_max;
                }
            }

            // Upper 16 rows (j = 16..31): finish rows 16..31 and stage into SLM.
            if (bt > 16) {
                float vb_hi[16];
                float vb1_max = 0.0f;
                unroll_for(int j = 0; j < 16; ++j) {
                    const int jj = 16 + j;
                    const float vv =
                        (jj < bt) ? convert_float(BLOCK_READN(half, 1, value + (long)(chunk_tok0 + jj) * v_token_stride + v_head_base, vt * 16))
                                  : 0.0f;
                    const float vbj = beta_s[jj] * vv;
                    vb_hi[j] = vbj;
                    vb1_max = fmax(vb1_max, fabs(vbj));
                }
                const float inv_vb1_max = FUNC_CALL(safe_rcp)(vb1_max);

                const int8 bv1 = (int8)(
                    as_int((half2)(convert_half_rte(vb_hi[0] * inv_vb1_max), convert_half_rte(vb_hi[1] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[2] * inv_vb1_max), convert_half_rte(vb_hi[3] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[4] * inv_vb1_max), convert_half_rte(vb_hi[5] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[6] * inv_vb1_max), convert_half_rte(vb_hi[7] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[8] * inv_vb1_max), convert_half_rte(vb_hi[9] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[10] * inv_vb1_max), convert_half_rte(vb_hi[11] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[12] * inv_vb1_max), convert_half_rte(vb_hi[13] * inv_vb1_max))),
                    as_int((half2)(convert_half_rte(vb_hi[14] * inv_vb1_max), convert_half_rte(vb_hi[15] * inv_vb1_max))));

                const float8 u2_rb = fma(intel_sub_group_f16_f16_matrix_mad_k16(au_21, bv1, (float8)(0.0f)), (float8)(vb1_max), u2_lo);
                STAGE_U_PAIR(1, 0, 16, u2_rb.s0, 17, u2_rb.s1, 1.0f);
                STAGE_U_PAIR(1, 1, 18, u2_rb.s2, 19, u2_rb.s3, 1.0f);
                STAGE_U_PAIR(1, 2, 20, u2_rb.s4, 21, u2_rb.s5, 1.0f);
                STAGE_U_PAIR(1, 3, 22, u2_rb.s6, 23, u2_rb.s7, 1.0f);

                const float8 u3_rb = fma(intel_sub_group_f16_f16_matrix_mad_k16(au_31, bv1, (float8)(0.0f)), (float8)(vb1_max), u3_lo);
                STAGE_U_PAIR(1, 4, 24, u3_rb.s0, 25, u3_rb.s1, 1.0f);
                STAGE_U_PAIR(1, 5, 26, u3_rb.s2, 27, u3_rb.s3, 1.0f);
                STAGE_U_PAIR(1, 6, 28, u3_rb.s4, 29, u3_rb.s5, 1.0f);
                STAGE_U_PAIR(1, 7, 30, u3_rb.s6, 31, u3_rb.s7, 1.0f);
            } else {
                unroll_for(int p = 0; p < 8; ++p) {
                    u_pack_slm_u32[((v_sub * 2 + 1) * 8 + m_idx) * 8 + p] = 0u;
                }
            }

            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
            const long u_base = (ch_idx * (V_HEAD_DIM / 8) + 2 * vt) * 256;
            BLOCK_WRITEN(half, 8, U_buf, u_base + 0, BLOCK_READN_SLM(half, 8, u_pack_slm_h, 0));
            BLOCK_WRITEN(half, 8, U_buf, u_base + 128, BLOCK_READN_SLM(half, 8, u_pack_slm_h, 128));
            BLOCK_WRITEN(half, 8, U_buf, u_base + 256, BLOCK_READN_SLM(half, 8, u_pack_slm_h, 256));
            BLOCK_WRITEN(half, 8, U_buf, u_base + 384, BLOCK_READN_SLM(half, 8, u_pack_slm_h, 384));
            sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        }
#undef STAGE_U_PAIR
    }
}

#elif (WY_STAGE == 1)

#ifndef WY_STATE_SG_NUM
#    define WY_STATE_SG_NUM 4
#endif

__attribute__((reqd_work_group_size(SUBGROUP_SIZE, WY_STATE_SG_NUM, 1)))
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(pgdn_wy_state_out_fused)
(__global half* recurrent_state_table,
 const __global int* subsequence_begins,
 const __global int* block_indices,
 const __global int* block_indices_begins,
 const __global int* past_lens,
 const __global int* cache_interval,
 const __global half* W_buf,
 const __global half* U_buf,
 const __global half* K_norm_buf,
 const __global half* Q_gamma_buf,
 const __global half* M_qk_buf,
 const __global float* Gamma_buf,
 __global half* output,
 int scalar_meta_mask,
 int seq0_token_begin,
 int seq0_token_end,
 int seq0_block_begin,
 int seq0_past_len,
 int seq0_interval,
 int seq0_init_block,
 int seq0_next_block) {
    __local int w_slm[XMX_KT][2][128] __attribute__((aligned(16)));
    __local int qg_slm[XMX_KT][2][128] __attribute__((aligned(16)));
    __local int kn_slm[XMX_KT][2][128] __attribute__((aligned(16)));
    __local int mqk_slm[3][128] __attribute__((aligned(16)));
    __local float gamma_slm[164] __attribute__((aligned(16)));
    __local uint out_slm[32][WY_STATE_SG_NUM * 4] __attribute__((aligned(16)));

    const int lane = (int)get_sub_group_local_id();
    const int sg_id = (int)get_sub_group_id();
    const int tid = sg_id * 16 + lane;
    const int v_tile = (int)get_global_id(1);
    const int h = (int)get_global_id(2);
    const int hk = h / (V_HEAD_NUM / K_HEAD_NUM);
    const int start_iv = v_tile * 8;
    const int wg_v_base = (int)get_group_id(1) * (WY_STATE_SG_NUM * 8);

    const int token_begin = (scalar_meta_mask & 1) ? seq0_token_begin : subsequence_begins[0];
    const int token_end = (scalar_meta_mask & 1) ? seq0_token_end : subsequence_begins[1];
    const int seq_tokens = token_end - token_begin;
    if (seq_tokens <= 0) {
        return;
    }

    const int active_chunks = (seq_tokens + 31) >> 5;
    const int block_begin = (scalar_meta_mask & 2) ? seq0_block_begin : block_indices_begins[0];
    const int past_len = (scalar_meta_mask & 8) ? seq0_past_len : past_lens[0];
    const int interval = (scalar_meta_mask & 16) ? seq0_interval : cache_interval[0];
    const int prev_nums = (interval > 0) ? (past_len % interval) : 0;
    const int init_block = (scalar_meta_mask & 4) ? seq0_init_block : block_indices[block_begin];
    const long state_stride = (long)V_HEAD_DIM * K_HEAD_DIM;

    const __global int* w_i32 = (const __global int*)W_buf;
    const __global int* qg_i32 = (const __global int*)Q_gamma_buf;
    const __global int* kn_i32 = (const __global int*)K_norm_buf;
    const __global int* mqk_i32 = (const __global int*)M_qk_buf;

    float8 S[XMX_KT];
    FUNC_CALL(wy_state_load)(recurrent_state_table + (long)(init_block * V_HEAD_NUM + h) * state_stride + (long)start_iv * K_HEAD_DIM, S);

    int slot = 1;

    for (int c = 0; c < active_chunks; ++c) {
        const int chunk_tok0 = token_begin + (c << 5);
        const int bt = min(32, seq_tokens - (c << 5));
        const long ch_idx = (long)c * V_HEAD_NUM + h;
        const long kh_idx = (long)c * K_HEAD_NUM + hk;
        const __global float* gamma_ptr = Gamma_buf + ch_idx * WY_GAMMA_STRIDE;

        // 1) Cooperatively stage chunk c's VNNI W_c, Q_gamma_c, K_norm_bkt_c, M_qk_c, and Gamma_c into SLM.
        for (int blk = sg_id; blk < 2 * XMX_KT; blk += WY_STATE_SG_NUM) {
            const int kt = blk >> 1;
            const int half_idx = blk & 1;
            const long src_off = (ch_idx * 2 * XMX_KT + blk) * 128;
            const long kn_src_off = (kh_idx * 2 * XMX_KT + blk) * 128;
            FUNC_CALL(slm_write_int8)(&w_slm[kt][half_idx][0], BLOCK_READN(int, 8, w_i32, src_off), lane);
            FUNC_CALL(slm_write_int8)(&qg_slm[kt][half_idx][0], BLOCK_READN(int, 8, qg_i32, src_off), lane);
            FUNC_CALL(slm_write_int8)(&kn_slm[kt][half_idx][0], BLOCK_READN(int, 8, kn_i32, kn_src_off), lane);
        }
        for (int m_idx = sg_id; m_idx < 3; m_idx += WY_STATE_SG_NUM) {
            const int src_tile = (m_idx == 0) ? 0 : (m_idx + 1);
            FUNC_CALL(slm_write_int8)(&mqk_slm[m_idx][0], BLOCK_READN(int, 8, mqk_i32, (ch_idx * 4 + src_tile) * 128), lane);
        }
        for (int idx = tid; idx <= 160; idx += WY_STATE_SG_NUM * 16) {
            gamma_slm[idx] = gamma_ptr[idx];
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // 2) Load coalesced V-tile-major U_corr for t = 0..15 and t = 16..31 (read-once, zero write-back!).
        const long u_tile_base = (ch_idx * (V_HEAD_DIM / 8) + v_tile) * 256;
        // all lanes take part in the block reads, the rows past bt are dropped afterwards
        const float8 u0_read = convert_float8(BLOCK_READN(half, 8, U_buf, u_tile_base + 0));
        const float8 u1_read = convert_float8(BLOCK_READN(half, 8, U_buf, u_tile_base + 128));
        float8 u0 = (lane < bt) ? u0_read : (float8)(0.0f);
        float8 u1 = (16 + lane < bt) ? u1_read : (float8)(0.0f);

        // 3) Compute per-row dynamic scale of S ONCE and fuse BOTH S * W_c^T and S * Q_c^T on XMX DPAS!
        float8 s_max = (float8)(0.0f);
        unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
            s_max = fmax(s_max, fabs(S[kt]));
        }
        s_max = FUNC_CALL(reduce_max_f8)(s_max);
        const float8 inv_s_max = FUNC_CALL(safe_rcp_f8)(s_max);

        float8 acc0 = (float8)(0.0f);
        float8 acc1 = (float8)(0.0f);
        float8 o0 = (float8)(0.0f);
        float8 o1 = (float8)(0.0f);
        unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
            const short8 s_a = as_short8(convert_half8_rte(S[kt] * inv_s_max));
            const int8 bw0 = BLOCK_READN_SLM(int, 8, &w_slm[kt][0][0], 0);
            const int8 bq0 = BLOCK_READN_SLM(int, 8, &qg_slm[kt][0][0], 0);
            acc0 = intel_sub_group_f16_f16_matrix_mad_k16(s_a, bw0, acc0);
            o0 = intel_sub_group_f16_f16_matrix_mad_k16(s_a, bq0, o0);
            if (bt > 16) {
                const int8 bw1 = BLOCK_READN_SLM(int, 8, &w_slm[kt][1][0], 0);
                const int8 bq1 = BLOCK_READN_SLM(int, 8, &qg_slm[kt][1][0], 0);
                acc1 = intel_sub_group_f16_f16_matrix_mad_k16(s_a, bw1, acc1);
                o1 = intel_sub_group_f16_f16_matrix_mad_k16(s_a, bq1, o1);
            }
        }

        const float w_scale0 = gamma_slm[96 + lane];
        const float w_scale1 = gamma_slm[96 + 16 + lane];
        u0 = (lane < bt) ? fma(-acc0, s_max * w_scale0, u0) : (float8)(0.0f);
        u1 = (16 + lane < bt) ? fma(-acc1, s_max * w_scale1, u1) : (float8)(0.0f);

        // 4) Finalize inter-chunk + intra-chunk output O = (S * Q_c^T) * gamma_init + U * M_qk^T and stage in SLM.
        o0 *= s_max * gamma_slm[64 + lane];
        o1 *= s_max * gamma_slm[64 + 16 + lane];

        {
            const float8 u0_intra_max = FUNC_CALL(reduce_max_f8)(fabs(u0));
            const short8 u0_intra_a = as_short8(convert_half8_rte(u0 * FUNC_CALL(safe_rcp_f8)(u0_intra_max)));
            const int8 bm00 = BLOCK_READN_SLM(int, 8, &mqk_slm[0][0], 0);
            const float8 intra0 = intel_sub_group_f16_f16_matrix_mad_k16(u0_intra_a, bm00, (float8)(0.0f));
            o0 = fma(intra0, u0_intra_max * gamma_slm[128 + lane], o0);

            const uint4 o0_u32 = as_uint4(convert_half8_rte(o0));
            out_slm[lane][sg_id * 4 + 0] = o0_u32.s0;
            out_slm[lane][sg_id * 4 + 1] = o0_u32.s1;
            out_slm[lane][sg_id * 4 + 2] = o0_u32.s2;
            out_slm[lane][sg_id * 4 + 3] = o0_u32.s3;

            if (bt > 16) {
                const float8 u1_intra_max = FUNC_CALL(reduce_max_f8)(fabs(u1));
                const short8 u1_intra_a = as_short8(convert_half8_rte(u1 * FUNC_CALL(safe_rcp_f8)(u1_intra_max)));
                const int8 bm01 = BLOCK_READN_SLM(int, 8, &mqk_slm[1][0], 0);
                const int8 bm11 = BLOCK_READN_SLM(int, 8, &mqk_slm[2][0], 0);
                const float8 intra1_0 = intel_sub_group_f16_f16_matrix_mad_k16(u0_intra_a, bm01, (float8)(0.0f));
                const float8 intra1_1 = intel_sub_group_f16_f16_matrix_mad_k16(u1_intra_a, bm11, (float8)(0.0f));
                o1 = fma(fma(intra1_0, u0_intra_max, intra1_1 * u1_intra_max), (float8)(gamma_slm[128 + 16 + lane]), o1);

                const uint4 o1_u32 = as_uint4(convert_half8_rte(o1));
                out_slm[16 + lane][sg_id * 4 + 0] = o1_u32.s0;
                out_slm[16 + lane][sg_id * 4 + 1] = o1_u32.s1;
                out_slm[16 + lane][sg_id * 4 + 2] = o1_u32.s2;
                out_slm[16 + lane][sg_id * 4 + 3] = o1_u32.s3;
            }
        }

        // 5) Mid-chunk snapshots (if any cache_interval boundary falls strictly before bt - 1).
        if (interval > 0 && bt >= 2) {
            const int first_cached = prev_nums + (c << 5) + 1;
            const int last_mid_cached = prev_nums + (c << 5) + bt - 1;
            if ((last_mid_cached / interval) > ((first_cached - 1) / interval)) {
                const __local float* g_slm = gamma_slm + 32;
                for (int lt_in_chunk = 0; lt_in_chunk <= bt - 2; ++lt_in_chunk) {
                    const int cur_cached = prev_nums + (c << 5) + lt_in_chunk + 1;
                    if ((cur_cached % interval) == 0) {
                        const int s_len = lt_in_chunk + 1;
                        float g_mid_all = 1.0f;
                        float g_mid0 = (lane < s_len) ? 1.0f : 0.0f;
                        float g_mid1 = (16 + lane < s_len) ? 1.0f : 0.0f;
                        for (int m = 0; m < s_len; ++m) {
                            const float gm = g_slm[m];
                            g_mid_all *= gm;
                            if (m > lane && lane < s_len) {
                                g_mid0 *= gm;
                            }
                            if (m > 16 + lane && 16 + lane < s_len) {
                                g_mid1 *= gm;
                            }
                        }

                        const float8 um0 = u0 * g_mid0;
                        const float8 um0_max = FUNC_CALL(reduce_max_f8)(fabs(um0));
                        const short8 um0_a = as_short8(convert_half8_rte(um0 * FUNC_CALL(safe_rcp_f8)(um0_max)));

                        const float8 um1 = u1 * g_mid1;
                        const float8 um1_max = FUNC_CALL(reduce_max_f8)(fabs(um1));
                        const short8 um1_a = as_short8(convert_half8_rte(um1 * FUNC_CALL(safe_rcp_f8)(um1_max)));

                        const int snap_block = (slot == 1 && (scalar_meta_mask & 4)) ? seq0_next_block : block_indices[block_begin + slot];
                        slot++;
                        __global half* snap_sp =
                            recurrent_state_table + (long)(snap_block * V_HEAD_NUM + h) * state_stride + (long)start_iv * K_HEAD_DIM;

                        unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
                            const int8 bkt0 = BLOCK_READN_SLM(int, 8, &kn_slm[kt][0][0], 0);
                            const float8 dm0 = intel_sub_group_f16_f16_matrix_mad_k16(um0_a, bkt0, (float8)(0.0f));
                            float8 s_mid = fma(S[kt], (float8)(g_mid_all), dm0 * um0_max);
                            if (s_len > 16) {
                                const int8 bkt1 = BLOCK_READN_SLM(int, 8, &kn_slm[kt][1][0], 0);
                                const float8 dm1 = intel_sub_group_f16_f16_matrix_mad_k16(um1_a, bkt1, (float8)(0.0f));
                                s_mid = fma(dm1, um1_max, s_mid);
                            }
                            const half8 h8 = convert_half8_rte(s_mid);
                            BLOCK_WRITEN(half, 1, snap_sp, 0 * K_HEAD_DIM + kt * 16, h8.s0);
                            BLOCK_WRITEN(half, 1, snap_sp, 1 * K_HEAD_DIM + kt * 16, h8.s1);
                            BLOCK_WRITEN(half, 1, snap_sp, 2 * K_HEAD_DIM + kt * 16, h8.s2);
                            BLOCK_WRITEN(half, 1, snap_sp, 3 * K_HEAD_DIM + kt * 16, h8.s3);
                            BLOCK_WRITEN(half, 1, snap_sp, 4 * K_HEAD_DIM + kt * 16, h8.s4);
                            BLOCK_WRITEN(half, 1, snap_sp, 5 * K_HEAD_DIM + kt * 16, h8.s5);
                            BLOCK_WRITEN(half, 1, snap_sp, 6 * K_HEAD_DIM + kt * 16, h8.s6);
                            BLOCK_WRITEN(half, 1, snap_sp, 7 * K_HEAD_DIM + kt * 16, h8.s7);
                        }
                    }
                }
            }
        }

        // 6) Advance S to end of chunk c via XMX DPAS using SLM-resident K_norm_bkt.
        const float gamma_end0 = gamma_slm[lane];
        const float gamma_end1 = gamma_slm[16 + lane];
        const float gamma_all = gamma_slm[160];

        const float8 u0_tilde = u0 * gamma_end0;
        const float8 u0_max = FUNC_CALL(reduce_max_f8)(fabs(u0_tilde));
        const short8 u0_a = as_short8(convert_half8_rte(u0_tilde * FUNC_CALL(safe_rcp_f8)(u0_max)));

        const float8 u1_tilde = u1 * gamma_end1;
        const float8 u1_max = FUNC_CALL(reduce_max_f8)(fabs(u1_tilde));
        const short8 u1_a = as_short8(convert_half8_rte(u1_tilde * FUNC_CALL(safe_rcp_f8)(u1_max)));

        unroll_for(int kt = 0; kt < XMX_KT; ++kt) {
            const int8 bkt0 = BLOCK_READN_SLM(int, 8, &kn_slm[kt][0][0], 0);
            const float8 d0 = intel_sub_group_f16_f16_matrix_mad_k16(u0_a, bkt0, (float8)(0.0f));
            float8 s_next = fma(S[kt], (float8)(gamma_all), d0 * u0_max);
            if (bt > 16) {
                const int8 bkt1 = BLOCK_READN_SLM(int, 8, &kn_slm[kt][1][0], 0);
                const float8 d1 = intel_sub_group_f16_f16_matrix_mad_k16(u1_a, bkt1, (float8)(0.0f));
                s_next = fma(d1, u1_max, s_next);
            }
            S[kt] = s_next;
        }

        // 7) End-of-chunk / end-of-sequence snapshot.
        const int end_cached = prev_nums + (c << 5) + bt;
        if ((interval > 0 && (end_cached % interval) == 0) || (c == active_chunks - 1)) {
            const int snap_block = (slot == 1 && (scalar_meta_mask & 4)) ? seq0_next_block : block_indices[block_begin + slot];
            slot++;
            __global half* snap_sp =
                recurrent_state_table + (long)(snap_block * V_HEAD_NUM + h) * state_stride + (long)start_iv * K_HEAD_DIM;
            FUNC_CALL(wy_state_store)(snap_sp, S);
        }

        // 8) Synchronize SLM before next chunk's cooperative load and flush coalesced output cachelines.
        barrier(CLK_LOCAL_MEM_FENCE);
#if (WY_STATE_SG_NUM == 8)
        for (int t = sg_id; t < bt; t += 8) {
            const uint2 out_val = (uint2)(out_slm[t][lane], out_slm[t][16 + lane]);
            __global uint* dst_u32 =
                (__global uint*)(output + ((long)(chunk_tok0 + t) * V_HEAD_NUM + h) * V_HEAD_DIM + wg_v_base);
            BLOCK_WRITEN(uint, 2, dst_u32, 0, out_val);
        }
#elif (WY_STATE_SG_NUM == 4)
        for (int t = sg_id; t < bt; t += 4) {
            const uint out_val = out_slm[t][lane];
            __global uint* dst_u32 =
                (__global uint*)(output + ((long)(chunk_tok0 + t) * V_HEAD_NUM + h) * V_HEAD_DIM + wg_v_base);
            BLOCK_WRITEN(uint, 1, dst_u32, 0, out_val);
        }
#else
        const __local half* out_slm_h = (const __local half*)&out_slm[0][0];
        for (int t = sg_id; t < bt; t += 2) {
            const half out_val = out_slm_h[t * 16 + lane];
            __global half* dst_h = output + ((long)(chunk_tok0 + t) * V_HEAD_NUM + h) * V_HEAD_DIM + wg_v_base;
            BLOCK_WRITEN(half, 1, dst_h, 0, out_val);
        }
#endif
    }
}

#else
#    error "Unsupported WY_STAGE"
#endif

#undef XMX_KT
#undef XMX_VT
