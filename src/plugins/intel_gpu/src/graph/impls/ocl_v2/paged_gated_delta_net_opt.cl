// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#ifdef cl_intel_subgroups
#    pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif
#ifdef cl_intel_subgroups_short
#    pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#endif
#ifdef cl_intel_subgroup_local_block_io
#    pragma OPENCL EXTENSION cl_intel_subgroup_local_block_io : enable
#endif
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/sub_group_shuffle.cl"
#include "paged_gated_delta_net_type_utils.cl"

// Gated delta rule, S_t = a_t S_{t-1} (I - b_t k_t k_t^T) + b_t v_t k_t^T, o_t = S_t q_t.
//
// Multi-subgroup SLM-tiled d-on-lanes architecture:
//  - Each subgroup holds V_BLOCK_SIZE v-rows of S[d_v][d] distributed across
//    its SUBGROUP_SIZE lanes along the k axis (K_LANE_ELEMS floats per v-row
//    per lane), keeping the state inside standard 128-GRF mode for K_HEAD_DIM <= 128
//    so wide GPUs sustain high concurrent subgroup occupancy.
//  - SG_PER_WG consecutive v-tile subgroups form one workgroup covering
//    WG_V_ROWS = SG_PER_WG * V_BLOCK_SIZE v-rows of (seq, head).
//  - In each tile of TILE_T tokens, the SG_PER_WG subgroups cooperatively issue
//    parallel global reads for all TILE_T tokens, compute Q/K L2-normalization
//    and exp(gate) once per token instead of SG_PER_WG times, stage normalized
//    Q, K, V, exp(gate), beta into SLM, advance the in-register state across
//    all TILE_T tokens, and flush outputs with 16-lane coalesced SIMD stores.

#ifndef FUSE_QK_L2NORM
#    define FUSE_QK_L2NORM 0
#endif
#ifndef Q_L2_NORM_EPS
#    define Q_L2_NORM_EPS 1e-6f
#endif
#ifndef K_L2_NORM_EPS
#    define K_L2_NORM_EPS 1e-6f
#endif
#ifndef K_VEC_SIZE
#    define K_VEC_SIZE 1
#endif
#ifndef SG_PER_WG
#    define SG_PER_WG 8
#endif
#ifndef TILE_T
#    define TILE_T (2 * SG_PER_WG)
#endif
#ifndef ACC_WAYS
#    define ACC_WAYS 4
#endif
#ifndef QK_BLOCK_ALIGNED
#    define QK_BLOCK_ALIGNED 1
#endif

#if ((K_HEAD_DIM % 16) != 0) || ((K_HEAD_DIM % SUBGROUP_SIZE) != 0)
#    error "paged_gated_delta_net_opt requires K_HEAD_DIM divisible by 16 and SUBGROUP_SIZE"
#endif

#define K_LANE_ELEMS (K_HEAD_DIM / SUBGROUP_SIZE)
#define K_VEC_COUNT  (K_LANE_ELEMS / K_VEC_SIZE)
#define WG_V_ROWS    (SG_PER_WG * V_BLOCK_SIZE)
#define WAYS_D       (ACC_WAYS < K_LANE_ELEMS ? ACC_WAYS : K_LANE_ELEMS)

#if ((K_LANE_ELEMS % K_VEC_SIZE) != 0)
#    error "K_VEC_SIZE must divide K_LANE_ELEMS"
#endif

#if (K_VEC_SIZE == 8)
#    define PGDN_SPREAD(dst, f, c)                                             \
        dst[(c) * 8 + 0] = f.s0; dst[(c) * 8 + 1] = f.s1;                      \
        dst[(c) * 8 + 2] = f.s2; dst[(c) * 8 + 3] = f.s3;                      \
        dst[(c) * 8 + 4] = f.s4; dst[(c) * 8 + 5] = f.s5;                      \
        dst[(c) * 8 + 6] = f.s6; dst[(c) * 8 + 7] = f.s7
#    define PGDN_CHUNK_DECV(KT, v) PGDN_DECV(KT, v, 8)
#    define PGDN_GATHER(src, c)                                                \
        (float8)(src[(c) * 8 + 0], src[(c) * 8 + 1], src[(c) * 8 + 2],         \
                 src[(c) * 8 + 3], src[(c) * 8 + 4], src[(c) * 8 + 5],         \
                 src[(c) * 8 + 6], src[(c) * 8 + 7])
#    define PGDN_CHUNK_ENCV(KT, f) PGDN_ENCV(KT, f, 8)
#elif (K_VEC_SIZE == 4)
#    define PGDN_SPREAD(dst, f, c)                                             \
        dst[(c) * 4 + 0] = f.s0; dst[(c) * 4 + 1] = f.s1;                      \
        dst[(c) * 4 + 2] = f.s2; dst[(c) * 4 + 3] = f.s3
#    define PGDN_CHUNK_DECV(KT, v) PGDN_DECV(KT, v, 4)
#    define PGDN_GATHER(src, c)                                                \
        (float4)(src[(c) * 4 + 0], src[(c) * 4 + 1], src[(c) * 4 + 2], src[(c) * 4 + 3])
#    define PGDN_CHUNK_ENCV(KT, f) PGDN_ENCV(KT, f, 4)
#elif (K_VEC_SIZE == 2)
#    define PGDN_SPREAD(dst, f, c)                                             \
        dst[(c) * 2 + 0] = f.s0; dst[(c) * 2 + 1] = f.s1
#    define PGDN_CHUNK_DECV(KT, v) PGDN_DECV(KT, v, 2)
#    define PGDN_GATHER(src, c)    (float2)(src[(c) * 2 + 0], src[(c) * 2 + 1])
#    define PGDN_CHUNK_ENCV(KT, f) PGDN_ENCV(KT, f, 2)
#else
#    define PGDN_SPREAD(dst, f, c) dst[(c)] = f
#    define PGDN_CHUNK_DECV(KT, v) PGDN_SDEC(KT, v)
#    define PGDN_GATHER(src, c)    src[(c)]
#    define PGDN_CHUNK_ENCV(KT, f) PGDN_SENC(KT, f)
#endif

#define PGDN_READ_CHUNK(TYPE, KT, dst, p, base, c)                             \
    do {                                                                       \
        const MAKE_VECTOR_TYPE(float, K_VEC_SIZE) _f = PGDN_CHUNK_DECV(        \
            KT, BLOCK_READN(TYPE, K_VEC_SIZE, (p),                             \
                            (base) + (c) * K_VEC_SIZE * SUBGROUP_SIZE));       \
        PGDN_SPREAD(dst, _f, c);                                               \
    } while (0)

#define PGDN_READ_LANE(TYPE, KT, dst, p, base)                                 \
    do {                                                                       \
        unroll_for(int _c = 0; _c < K_VEC_COUNT; ++_c)                         \
            PGDN_READ_CHUNK(TYPE, KT, dst, p, base, _c);                       \
    } while (0)

#define PGDN_LANE_READ(KT, dst, p, base, lane)                                 \
    do {                                                                       \
        unroll_for(int _e = 0; _e < K_LANE_ELEMS; ++_e)                        \
            (dst)[_e] = PGDN_SDEC(KT, (p)[(base) + _e * SUBGROUP_SIZE + (lane)]); \
    } while (0)

#define PGDN_LANE_WRITE(KT, p, base, src, lane)                                \
    do {                                                                       \
        unroll_for(int _e = 0; _e < K_LANE_ELEMS; ++_e)                        \
            (p)[(base) + _e * SUBGROUP_SIZE + (lane)] = PGDN_SENC(KT, (src)[_e]); \
    } while (0)

// Use subgroup block IO only when each chunk spans >= 8 bytes/lane (>= 128 B =
// >= 2 GRFs on SIMD16), avoiding sub-GRF 16-bit block IO hazards at small K_HEAD_DIM.
#if (K_VEC_SIZE * INPUT3_TYPE_SIZE) >= 8
#    define S_READ(dst, p, base, lane) PGDN_READ_LANE(INPUT3_TYPE, S_KT, dst, p, base)
#    define S_WRITE(p, base, src, lane)                                        \
        do {                                                                   \
            unroll_for(int _c = 0; _c < K_VEC_COUNT; ++_c)                     \
                BLOCK_WRITEN(INPUT3_TYPE, K_VEC_SIZE, (p),                     \
                             (base) + _c * K_VEC_SIZE * SUBGROUP_SIZE,         \
                             PGDN_CHUNK_ENCV(S_KT, PGDN_GATHER(src, _c)));     \
        } while (0)
#else
#    define S_READ(dst, p, base, lane)  PGDN_LANE_READ(S_KT, dst, p, base, lane)
#    define S_WRITE(p, base, src, lane) PGDN_LANE_WRITE(S_KT, p, base, src, lane)
#endif

#if QK_BLOCK_ALIGNED && ((K_VEC_SIZE * INPUT0_TYPE_SIZE) >= 8)
#    define Q_READ(dst, p, lane) PGDN_READ_LANE(INPUT0_TYPE, Q_KT, dst, p, 0)
#else
#    define Q_READ(dst, p, lane) PGDN_LANE_READ(Q_KT, dst, p, 0, lane)
#endif

#if QK_BLOCK_ALIGNED && ((K_VEC_SIZE * INPUT1_TYPE_SIZE) >= 8)
#    define K_READ(dst, p, lane) PGDN_READ_LANE(INPUT1_TYPE, K_KT, dst, p, 0)
#else
#    define K_READ(dst, p, lane) PGDN_LANE_READ(K_KT, dst, p, 0, lane)
#endif

#if defined(cl_intel_subgroup_local_block_io) && ((K_LANE_ELEMS % 8) == 0)
#    define PGDN_SLM_WRITE_LANE(slm_row, src, lane)                            \
        do {                                                                   \
            unroll_for(int _c = 0; _c < K_LANE_ELEMS / 8; ++_c) {              \
                const float8 _v = (float8)(                                    \
                    (src)[_c * 8 + 0], (src)[_c * 8 + 1],                      \
                    (src)[_c * 8 + 2], (src)[_c * 8 + 3],                      \
                    (src)[_c * 8 + 4], (src)[_c * 8 + 5],                      \
                    (src)[_c * 8 + 6], (src)[_c * 8 + 7]);                     \
                intel_sub_group_block_write8(                                  \
                    (__local uint*)((slm_row) + _c * 8 * SUBGROUP_SIZE),       \
                    as_uint8(_v));                                             \
            }                                                                  \
        } while (0)
#    define PGDN_SLM_READ_LANE(dst, slm_row, lane)                             \
        do {                                                                   \
            unroll_for(int _c = 0; _c < K_LANE_ELEMS / 8; ++_c) {              \
                const float8 _v = as_float8(intel_sub_group_block_read8(       \
                    (const __local uint*)((slm_row) + _c * 8 * SUBGROUP_SIZE)));\
                (dst)[_c * 8 + 0] = _v.s0; (dst)[_c * 8 + 1] = _v.s1;          \
                (dst)[_c * 8 + 2] = _v.s2; (dst)[_c * 8 + 3] = _v.s3;          \
                (dst)[_c * 8 + 4] = _v.s4; (dst)[_c * 8 + 5] = _v.s5;          \
                (dst)[_c * 8 + 6] = _v.s6; (dst)[_c * 8 + 7] = _v.s7;          \
            }                                                                  \
        } while (0)
#elif defined(cl_intel_subgroup_local_block_io) && (K_LANE_ELEMS == 4)
#    define PGDN_SLM_WRITE_LANE(slm_row, src, lane)                            \
        do {                                                                   \
            const float4 _v = (float4)((src)[0], (src)[1], (src)[2], (src)[3]);\
            intel_sub_group_block_write4((__local uint*)(slm_row), as_uint4(_v)); \
        } while (0)
#    define PGDN_SLM_READ_LANE(dst, slm_row, lane)                             \
        do {                                                                   \
            const float4 _v = as_float4(                                       \
                intel_sub_group_block_read4((const __local uint*)(slm_row)));  \
            (dst)[0] = _v.s0; (dst)[1] = _v.s1;                                \
            (dst)[2] = _v.s2; (dst)[3] = _v.s3;                                \
        } while (0)
#else
#    define PGDN_SLM_WRITE_LANE(slm_row, src, lane)                            \
        do {                                                                   \
            unroll_for(int _e = 0; _e < K_LANE_ELEMS; ++_e)                    \
                (slm_row)[_e * SUBGROUP_SIZE + (lane)] = (src)[_e];            \
        } while (0)
#    define PGDN_SLM_READ_LANE(dst, slm_row, lane)                             \
        do {                                                                   \
            unroll_for(int _e = 0; _e < K_LANE_ELEMS; ++_e)                    \
                (dst)[_e] = (slm_row)[_e * SUBGROUP_SIZE + (lane)];            \
        } while (0)
#endif

inline void FUNC(l2_normalize_qk)(float* qq, float* kk, float scale_factor) {
#if FUSE_QK_L2NORM
    float qs = 0.0f, ks = 0.0f;
    unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) {
        qs = fma(qq[c], qq[c], qs);
        ks = fma(kk[c], kk[c], ks);
    }
    const float q_scale = rsqrt(sub_group_reduce_add(qs) + Q_L2_NORM_EPS) * scale_factor;
    const float k_scale = rsqrt(sub_group_reduce_add(ks) + K_L2_NORM_EPS);
#else
    const float q_scale = scale_factor;
    const float k_scale = 1.0f;
#endif
    unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) {
        qq[c] *= q_scale;
        kk[c] *= k_scale;
    }
}

inline void FUNC(load_v_row_slm)(__local float* slm_v_row,
                                 const __global INPUT2_TYPE* vp,
                                 int wg_start_iv,
                                 int lane) {
#if (V_HEAD_DIM % WG_V_ROWS) == 0
    (void)wg_start_iv;
#    if (WG_V_ROWS >= SUBGROUP_SIZE) && ((WG_V_ROWS % SUBGROUP_SIZE) == 0)
    unroll_for(int r = 0; r < WG_V_ROWS / SUBGROUP_SIZE; ++r) {
        const int idx = r * SUBGROUP_SIZE + lane;
        slm_v_row[idx] = PGDN_SDEC(V_KT, vp[idx]);
    }
#    else
    for (int idx = lane; idx < WG_V_ROWS; idx += SUBGROUP_SIZE) {
        slm_v_row[idx] = PGDN_SDEC(V_KT, vp[idx]);
    }
#    endif
#else
    for (int idx = lane; idx < WG_V_ROWS; idx += SUBGROUP_SIZE) {
        slm_v_row[idx] = (wg_start_iv + idx < V_HEAD_DIM) ? PGDN_SDEC(V_KT, vp[idx]) : 0.0f;
    }
#endif
}

inline void FUNC(store_v_row_slm)(__global OUTPUT_TYPE* op,
                                  const __local float* slm_v_row,
                                  int wg_start_iv,
                                  int lane) {
#if (V_HEAD_DIM % WG_V_ROWS) == 0
    (void)wg_start_iv;
#    if (WG_V_ROWS >= SUBGROUP_SIZE) && ((WG_V_ROWS % SUBGROUP_SIZE) == 0)
    unroll_for(int r = 0; r < WG_V_ROWS / SUBGROUP_SIZE; ++r) {
        const int idx = r * SUBGROUP_SIZE + lane;
        op[idx] = PGDN_SENC(O_KT, slm_v_row[idx]);
    }
#    else
    for (int idx = lane; idx < WG_V_ROWS; idx += SUBGROUP_SIZE) {
        op[idx] = PGDN_SENC(O_KT, slm_v_row[idx]);
    }
#    endif
#else
    for (int idx = lane; idx < WG_V_ROWS; idx += SUBGROUP_SIZE) {
        if (wg_start_iv + idx < V_HEAD_DIM) {
            op[idx] = PGDN_SENC(O_KT, slm_v_row[idx]);
        }
    }
#endif
}

// Cooperatively stage `step_len` tokens into SLM. On full tiles with
// TILE_T == 2 * SG_PER_WG, each subgroup issues both tokens' global reads
// back-to-back before reducing L2 norms so all 16 tokens' DRAM requests overlap.
inline void FUNC(stage_tile_slm)(__local float* slm_q,
                                 __local float* slm_k,
                                 __local float* slm_v,
                                 __local float* slm_g,
                                 __local float* slm_b,
                                 const __global INPUT0_TYPE* query,
                                 const __global INPUT1_TYPE* key,
                                 const __global INPUT2_TYPE* value,
                                 const __global INPUT4_TYPE* gate,
                                 const __global INPUT5_TYPE* beta,
                                 int token,
                                 int step_len,
                                 int h,
                                 int wg_start_iv,
                                 long q_head_base,
                                 long k_head_base,
                                 long v_head_base,
                                 int q_token_stride,
                                 int k_token_stride,
                                 int v_token_stride,
                                 float scale_factor,
                                 int sg,
                                 int lane) {
#if (TILE_T == 2 * SG_PER_WG) && ((V_HEAD_DIM % WG_V_ROWS) == 0) && (WG_V_ROWS >= SUBGROUP_SIZE) && ((WG_V_ROWS % SUBGROUP_SIZE) == 0)
    if (step_len == TILE_T) {
        const int t0 = sg;
        const int t1 = sg + SG_PER_WG;
        const int tok0 = token + t0;
        const int tok1 = token + t1;

        float q0[K_LANE_ELEMS], k0[K_LANE_ELEMS];
        float q1[K_LANE_ELEMS], k1[K_LANE_ELEMS];
        Q_READ(q0, query + (long)tok0 * q_token_stride + q_head_base, lane);
        K_READ(k0, key + (long)tok0 * k_token_stride + k_head_base, lane);
        Q_READ(q1, query + (long)tok1 * q_token_stride + q_head_base, lane);
        K_READ(k1, key + (long)tok1 * k_token_stride + k_head_base, lane);

        const __global INPUT2_TYPE* vp0 = value + (long)tok0 * v_token_stride + v_head_base + wg_start_iv;
        const __global INPUT2_TYPE* vp1 = value + (long)tok1 * v_token_stride + v_head_base + wg_start_iv;
        float v0[WG_V_ROWS / SUBGROUP_SIZE];
        float v1[WG_V_ROWS / SUBGROUP_SIZE];
        unroll_for(int r = 0; r < WG_V_ROWS / SUBGROUP_SIZE; ++r) {
            v0[r] = PGDN_SDEC(V_KT, vp0[r * SUBGROUP_SIZE + lane]);
            v1[r] = PGDN_SDEC(V_KT, vp1[r * SUBGROUP_SIZE + lane]);
        }

        const float raw_g0 = PGDN_SDEC(G_KT, gate[(long)tok0 * V_HEAD_NUM + h]);
        const float raw_b0 = PGDN_SDEC(B_KT, beta[(long)tok0 * V_HEAD_NUM + h]);
        const float raw_g1 = PGDN_SDEC(G_KT, gate[(long)tok1 * V_HEAD_NUM + h]);
        const float raw_b1 = PGDN_SDEC(B_KT, beta[(long)tok1 * V_HEAD_NUM + h]);

#    if FUSE_QK_L2NORM
        float qs0 = 0.0f, ks0 = 0.0f, qs1 = 0.0f, ks1 = 0.0f;
        unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) {
            qs0 = fma(q0[c], q0[c], qs0);
            ks0 = fma(k0[c], k0[c], ks0);
            qs1 = fma(q1[c], q1[c], qs1);
            ks1 = fma(k1[c], k1[c], ks1);
        }
        const float q_scale0 = rsqrt(sub_group_reduce_add(qs0) + Q_L2_NORM_EPS) * scale_factor;
        const float k_scale0 = rsqrt(sub_group_reduce_add(ks0) + K_L2_NORM_EPS);
        const float q_scale1 = rsqrt(sub_group_reduce_add(qs1) + Q_L2_NORM_EPS) * scale_factor;
        const float k_scale1 = rsqrt(sub_group_reduce_add(ks1) + K_L2_NORM_EPS);
#    else
        const float q_scale0 = scale_factor, k_scale0 = 1.0f;
        const float q_scale1 = scale_factor, k_scale1 = 1.0f;
#    endif
        unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) {
            q0[c] *= q_scale0;
            k0[c] *= k_scale0;
            q1[c] *= q_scale1;
            k1[c] *= k_scale1;
        }

        PGDN_SLM_WRITE_LANE(slm_q + t0 * K_HEAD_DIM, q0, lane);
        PGDN_SLM_WRITE_LANE(slm_k + t0 * K_HEAD_DIM, k0, lane);
        PGDN_SLM_WRITE_LANE(slm_q + t1 * K_HEAD_DIM, q1, lane);
        PGDN_SLM_WRITE_LANE(slm_k + t1 * K_HEAD_DIM, k1, lane);
        unroll_for(int r = 0; r < WG_V_ROWS / SUBGROUP_SIZE; ++r) {
            slm_v[t0 * WG_V_ROWS + r * SUBGROUP_SIZE + lane] = v0[r];
            slm_v[t1 * WG_V_ROWS + r * SUBGROUP_SIZE + lane] = v1[r];
        }
        if (lane == 0) {
            slm_g[t0] = exp(raw_g0);
            slm_b[t0] = raw_b0;
            slm_g[t1] = exp(raw_g1);
            slm_b[t1] = raw_b1;
        }
        return;
    }
#endif
    for (int t_off = sg; t_off < step_len; t_off += SG_PER_WG) {
        const int tok = token + t_off;
        float q_reg[K_LANE_ELEMS], k_reg[K_LANE_ELEMS];
        Q_READ(q_reg, query + (long)tok * q_token_stride + q_head_base, lane);
        K_READ(k_reg, key + (long)tok * k_token_stride + k_head_base, lane);
        const __global INPUT2_TYPE* vp = value + (long)tok * v_token_stride + v_head_base + wg_start_iv;
        FUNC_CALL(load_v_row_slm)(slm_v + t_off * WG_V_ROWS, vp, wg_start_iv, lane);
        const long gb_idx = (long)tok * V_HEAD_NUM + h;
        const float raw_g = PGDN_SDEC(G_KT, gate[gb_idx]);
        const float raw_b = PGDN_SDEC(B_KT, beta[gb_idx]);
        FUNC_CALL(l2_normalize_qk)(q_reg, k_reg, scale_factor);
        PGDN_SLM_WRITE_LANE(slm_q + t_off * K_HEAD_DIM, q_reg, lane);
        PGDN_SLM_WRITE_LANE(slm_k + t_off * K_HEAD_DIM, k_reg, lane);
        if (lane == 0) {
            slm_g[t_off] = exp(raw_g);
            slm_b[t_off] = raw_b;
        }
    }
}

__attribute__((reqd_work_group_size(SG_PER_WG * SUBGROUP_SIZE, 1, 1)))
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(paged_gated_delta_net_opt)
(__global INPUT0_TYPE* query,
 __global INPUT1_TYPE* key,
 __global INPUT2_TYPE* value,
 __global INPUT3_TYPE* recurrent_state_table,
 __global INPUT4_TYPE* gate,
 __global INPUT5_TYPE* beta,
 __global INPUT6_TYPE* subsequence_begins,
 __global INPUT7_TYPE* block_indices,
 __global INPUT8_TYPE* block_indices_begins,
 __global INPUT9_TYPE* past_lens,
 __global INPUT10_TYPE* cache_interval,
 __global OUTPUT_TYPE* output,
 int num_sequences,
 int query_base_offset,
 int key_base_offset,
 int value_base_offset,
 int q_token_stride,
 int q_head_stride,
 int k_token_stride,
 int k_head_stride,
 int v_token_stride,
 int v_head_stride) {
    (void)num_sequences;
    const int wg_v = (int)get_group_id(0);
    const int h = (int)get_global_id(1);
    const int seq = (int)get_global_id(2);
    const int sg = (int)get_sub_group_id();
    const int lane = (int)get_sub_group_local_id();

    const int wg_start_iv = wg_v * WG_V_ROWS;
    const int start_iv = wg_start_iv + sg * V_BLOCK_SIZE;

    const int token_begin = subsequence_begins[seq];
    const int token_end = subsequence_begins[seq + 1];
    if (token_begin >= token_end) {
        return;
    }

    __local float slm_q[TILE_T * K_HEAD_DIM] __attribute__((aligned(64)));
    __local float slm_k[TILE_T * K_HEAD_DIM] __attribute__((aligned(64)));
    __local float slm_v[TILE_T * WG_V_ROWS] __attribute__((aligned(64)));
    __local float slm_g[TILE_T];
    __local float slm_b[TILE_T];

    const float scale_factor = SCALE_FACTOR;
    const int block_begin = block_indices_begins[seq];
    const int past_len = past_lens[seq];
    const int interval = cache_interval[seq];
    const int prev_nums = interval > 0 ? (past_len % interval) : 0;

    const int group_size = V_HEAD_NUM / K_HEAD_NUM;
    const int hk = h / group_size;
    const long q_head_base = (long)query_base_offset + (long)hk * q_head_stride;
    const long k_head_base = (long)key_base_offset + (long)hk * k_head_stride;
    const long v_head_base = (long)value_base_offset + (long)h * v_head_stride;
    const long state_stride = (long)K_HEAD_DIM * V_HEAD_DIM;

    const int initial_block_id = block_indices[block_begin];
    int next_block_id = block_indices[block_begin + 1];
    const long initial_base =
        (long)(initial_block_id * V_HEAD_NUM + h) * state_stride + (long)start_iv * K_HEAD_DIM;

    float state[V_BLOCK_SIZE][K_LANE_ELEMS];
    {
        const __global INPUT3_TYPE* sp = recurrent_state_table + initial_base;
#if (V_HEAD_DIM % WG_V_ROWS) == 0
        unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
            float row[K_LANE_ELEMS];
            S_READ(row, sp, p * K_HEAD_DIM, lane);
            unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) state[p][c] = row[c];
        }
#else
        unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
            if (start_iv + p < V_HEAD_DIM) {
                float row[K_LANE_ELEMS];
                S_READ(row, sp, p * K_HEAD_DIM, lane);
                unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) state[p][c] = row[c];
            } else {
                unroll_for(int c = 0; c < K_LANE_ELEMS; ++c) state[p][c] = 0.0f;
            }
        }
#endif
    }

    int token = token_begin;
    int slot = 1;
    int tokens_to_next_boundary =
        interval > 0 ? (prev_nums > 0 ? (interval - prev_nums) : interval) : (token_end - token_begin);

    while (token < token_end) {
        const int chunk_end = min(token + tokens_to_next_boundary, token_end);

        while (token < chunk_end) {
            const int step_len = min((int)TILE_T, chunk_end - token);

            FUNC_CALL(stage_tile_slm)(slm_q,
                                      slm_k,
                                      slm_v,
                                      slm_g,
                                      slm_b,
                                      query,
                                      key,
                                      value,
                                      gate,
                                      beta,
                                      token,
                                      step_len,
                                      h,
                                      wg_start_iv,
                                      q_head_base,
                                      k_head_base,
                                      v_head_base,
                                      q_token_stride,
                                      k_token_stride,
                                      v_token_stride,
                                      scale_factor,
                                      sg,
                                      lane);
            barrier(CLK_LOCAL_MEM_FENCE);

            float kv[K_LANE_ELEMS];
            PGDN_SLM_READ_LANE(kv, slm_k, lane);

            for (int t_off = 0; t_off < step_len; ++t_off) {
                const float b_g = slm_g[t_off];
                const float b_beta = slm_b[t_off];
                float v_val[V_BLOCK_SIZE];
                unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
                    v_val[p] = slm_v[t_off * WG_V_ROWS + sg * V_BLOCK_SIZE + p];
                }

                // Issue qv SLM read before Pass 1 so SLM latency hides behind
                // the h_k dot product and subgroup reduction.
                float qv[K_LANE_ELEMS];
                PGDN_SLM_READ_LANE(qv, slm_q + t_off * K_HEAD_DIM, lane);

                float part_hk[V_BLOCK_SIZE];
                unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
                    float acc[WAYS_D];
                    unroll_for(int a = 0; a < WAYS_D; ++a) {
                        state[p][a] *= b_g;
                        acc[a] = state[p][a] * kv[a];
                    }
                    unroll_for(int c = WAYS_D; c < K_LANE_ELEMS; ++c) {
                        state[p][c] *= b_g;
                        acc[c % WAYS_D] = fma(state[p][c], kv[c], acc[c % WAYS_D]);
                    }
                    float sum = 0.0f;
                    unroll_for(int a = 0; a < WAYS_D; ++a) sum += acc[a];
                    part_hk[p] = sum;
                }

                float update[V_BLOCK_SIZE];
                unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
                    const float h_k = sub_group_reduce_add(part_hk[p]);
                    update[p] = (v_val[p] - h_k) * b_beta;
                }

                float part_o[V_BLOCK_SIZE];
                unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
                    float acc[WAYS_D];
                    unroll_for(int a = 0; a < WAYS_D; ++a) {
                        state[p][a] = fma(update[p], kv[a], state[p][a]);
                        acc[a] = state[p][a] * qv[a];
                    }
                    unroll_for(int c = WAYS_D; c < K_LANE_ELEMS; ++c) {
                        state[p][c] = fma(update[p], kv[c], state[p][c]);
                        acc[c % WAYS_D] = fma(state[p][c], qv[c], acc[c % WAYS_D]);
                    }
                    float sum = 0.0f;
                    unroll_for(int a = 0; a < WAYS_D; ++a) sum += acc[a];
                    part_o[p] = sum;
                }

                // Preload next token's kv while reducing part_o, reusing kv[]
                // without extra registers.
                if (t_off + 1 < step_len) {
                    PGDN_SLM_READ_LANE(kv, slm_k + (t_off + 1) * K_HEAD_DIM, lane);
                }

                float o_val[V_BLOCK_SIZE];
                unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
                    o_val[p] = sub_group_reduce_add(part_o[p]);
                }

                if (lane == 0) {
                    unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
                        slm_v[t_off * WG_V_ROWS + sg * V_BLOCK_SIZE + p] = o_val[p];
                    }
                }
            }

            barrier(CLK_LOCAL_MEM_FENCE);
            for (int t_off = sg; t_off < step_len; t_off += SG_PER_WG) {
                const int tok = token + t_off;
                __global OUTPUT_TYPE* op_t = output + (long)(tok * V_HEAD_NUM + h) * V_HEAD_DIM + wg_start_iv;
                FUNC_CALL(store_v_row_slm)(op_t, slm_v + t_off * WG_V_ROWS, wg_start_iv, lane);
            }

            token += step_len;
        }

        const int block_id = next_block_id;
        slot++;
        if (token < token_end) {
            next_block_id = block_indices[block_begin + slot];
        }
        const long block_base =
            (long)(block_id * V_HEAD_NUM + h) * state_stride + (long)start_iv * K_HEAD_DIM;
        __global INPUT3_TYPE* sp_out = recurrent_state_table + block_base;
#if (V_HEAD_DIM % WG_V_ROWS) == 0
        unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
            S_WRITE(sp_out, p * K_HEAD_DIM, state[p], lane);
        }
#else
        unroll_for(int p = 0; p < V_BLOCK_SIZE; ++p) {
            if (start_iv + p < V_HEAD_DIM) {
                S_WRITE(sp_out, p * K_HEAD_DIM, state[p], lane);
            }
        }
#endif

        if (interval > 0) {
            tokens_to_next_boundary = interval;
        }
    }
}

#undef PGDN_SLM_READ_LANE
#undef PGDN_SLM_WRITE_LANE
#undef K_READ
#undef Q_READ
#undef S_WRITE
#undef S_READ
#undef PGDN_LANE_WRITE
#undef PGDN_LANE_READ
#undef PGDN_READ_LANE
#undef PGDN_READ_CHUNK
#undef PGDN_CHUNK_ENCV
#undef PGDN_GATHER
#undef PGDN_CHUNK_DECV
#undef PGDN_SPREAD
#undef WAYS_D
#undef WG_V_ROWS
#undef K_VEC_COUNT
#undef K_LANE_ELEMS
