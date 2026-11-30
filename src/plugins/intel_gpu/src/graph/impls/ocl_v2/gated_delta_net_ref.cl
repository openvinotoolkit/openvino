// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/sub_group_shuffle.cl"

#if ROUND_STATE
// Integer operations prevent the compiler from folding away the half conversion round trip.
inline float FUNC(round_state)(float x) {
    uint u = as_uint(x);
    uint magnitude = u & 0x7fffffffu;
    uint sign = u & 0x80000000u;
    if (magnitude >= 0x7f800000u)
        return x;
    if (magnitude >= 0x477ff000u)
        return as_float(sign | 0x7f800000u);
    if (magnitude >= 0x38800000u)
        return as_float((u + 0x0fffu + ((u >> 13) & 1u)) & 0xffffe000u);
    if (magnitude < 0x33000000u)
        return as_float(sign);
    uint shift = 126u - (magnitude >> 23);
    uint mantissa = (magnitude & 0x7fffffu) | 0x800000u;
    uint rounded = (mantissa + ((1u << (shift - 1u)) - 1u) + ((mantissa >> shift) & 1u)) >> shift;
    return as_float(as_uint(convert_float(rounded) * 0x1.0p-24f) | sign);
}
#endif

inline float FUNC(l2norm_scale)(float sum, float extra_scale, float eps) {
    sum = sub_group_reduce_add(sum);
    sum = sub_group_broadcast(sum, 0);
    return rsqrt(sum + eps) * extra_scale;
}

inline float FUNC(dot8_fma)(float8 a, float8 b) {
    float acc = a.s0 * b.s0;
    acc = fma(a.s1, b.s1, acc);
    acc = fma(a.s2, b.s2, acc);
    acc = fma(a.s3, b.s3, acc);
    acc = fma(a.s4, b.s4, acc);
    acc = fma(a.s5, b.s5, acc);
    acc = fma(a.s6, b.s6, acc);
    acc = fma(a.s7, b.s7, acc);
    return acc;
}

#if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
inline float8 FUNC(load_q8_as_float8)(const __global INPUT0_TYPE* p) {
#    if INPUT0_TYPE_SIZE == 2
    return convert_float8(vload8(0, (const __global half*)p));
#    elif INPUT0_TYPE_SIZE == 4
    return convert_float8(vload8(0, (const __global float*)p));
#    else
    float8 v = (float8)(0.0f);
#        pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = convert_float(p[i]);
    return v;
#    endif
}

inline float8 FUNC(load_k8_as_float8)(const __global INPUT1_TYPE* p) {
#    if INPUT1_TYPE_SIZE == 2
    return convert_float8(vload8(0, (const __global half*)p));
#    elif INPUT1_TYPE_SIZE == 4
    return convert_float8(vload8(0, (const __global float*)p));
#    else
    float8 v = (float8)(0.0f);
#        pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = convert_float(p[i]);
    return v;
#    endif
}

inline float4 FUNC(load_v4_as_float4)(const __global INPUT2_TYPE* p) {
#    if INPUT2_TYPE_SIZE == 2
    return convert_float4(vload4(0, (const __global half*)p));
#    elif INPUT2_TYPE_SIZE == 4
    return convert_float4(vload4(0, (const __global float*)p));
#    else
    float4 v = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#        pragma unroll
    for (int i = 0; i < 4; i++)
        v[i] = convert_float(p[i]);
    return v;
#    endif
}

inline void FUNC(
    prepare_qk)(const __global INPUT0_TYPE* q, const __global INPUT1_TYPE* k, int q_offset, int k_offset, int lane_k_base, float8* b_q, float8* b_k) {
    const int K_CHUNKS = K_HEAD_DIM / (SUBGROUP_SIZE * 8);
#    if FUSE_QK_L2NORM
    // normalize k and q (l2norm + q scale)
    float k_sum = 0.0f;
    float q_sum = 0.0f;
#        pragma unroll
    for (int c = 0; c < K_CHUNKS; c++) {
        int idx = lane_k_base + c * 8;
        float8 lane_k = FUNC(load_k8_as_float8)(k + k_offset + idx);
        float8 lane_q = FUNC(load_q8_as_float8)(q + q_offset + idx);
        b_k[c] = lane_k;
        b_q[c] = lane_q;
        k_sum += FUNC(dot8_fma)(lane_k, lane_k);
        q_sum += FUNC(dot8_fma)(lane_q, lane_q);
    }
    float k_scale = FUNC(l2norm_scale)(k_sum, 1.0f, K_L2_NORM_EPS);
    float q_scale = FUNC(l2norm_scale)(q_sum, SCALE_FACTOR, Q_L2_NORM_EPS);

#        pragma unroll
    for (int c = 0; c < K_CHUNKS; c++) {
        b_k[c] *= (float8)(k_scale);
        b_q[c] *= (float8)(q_scale);
    }
#    else
#        pragma unroll
    for (int c = 0; c < K_CHUNKS; c++) {
        int idx = lane_k_base + c * 8;
        float8 lane_k = FUNC(load_k8_as_float8)(k + k_offset + idx);
        float8 lane_q = FUNC(load_q8_as_float8)(q + q_offset + idx);
        b_k[c] = lane_k;
        b_q[c] = lane_q * (float8)(SCALE_FACTOR);
    }
#    endif
}
#else
inline void FUNC(prepare_qk)(__global INPUT0_TYPE* q, __global INPUT1_TYPE* k, int q_offset, int k_offset, float* k_scale, float* q_scale) {
    *k_scale = 1.0f;
    *q_scale = SCALE_FACTOR;
#    if FUSE_QK_L2NORM
    float k_sum = 0.0f;
    float q_sum = 0.0f;
    for (int k_idx = 0; k_idx < K_HEAD_DIM; k_idx++) {
        float k_val = convert_float(k[k_offset + k_idx]);
        float q_val = convert_float(q[q_offset + k_idx]);
        k_sum += k_val * k_val;
        q_sum += q_val * q_val;
    }
    *k_scale = rsqrt(k_sum + K_L2_NORM_EPS);
    *q_scale = rsqrt(q_sum + Q_L2_NORM_EPS) * SCALE_FACTOR;
#    endif
}
#endif

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(gated_delta_net_ref)
(__global INPUT0_TYPE* q,
 __global INPUT1_TYPE* k,
 __global INPUT2_TYPE* v,
 __global INPUT3_TYPE* initial_state,
 __global INPUT4_TYPE* g,
 __global INPUT5_TYPE* beta,
 __global OUTPUT_TYPE* output,
#if OUTPUT_STATE
 __global OUTPUT1_TYPE* output_state,
#endif
 int seq_len,
 int query_offset,
 int key_offset,
 int value_offset,
 int q_t_stride,
 int k_t_stride,
 int v_t_stride) {
    const int T_len = seq_len;
    const int H_len = V_HEAD_NUM;
    const int HK_len = K_HEAD_NUM;
    const int K_len = K_HEAD_DIM;
    const int V_len = V_HEAD_DIM;

    const int start_iv = get_group_id(2) * V_BLOCK_SIZE;
    const int b = get_global_id(0);
    const int h = get_global_id(1);
    const int lid = get_sub_group_local_id();

    const int Q_T_STRIDE = q_t_stride;
    const int K_T_STRIDE = k_t_stride;
    const int V_T_STRIDE = v_t_stride;
    const int Q_B_STRIDE = T_len * Q_T_STRIDE;
    const int K_B_STRIDE = T_len * K_T_STRIDE;
    const int V_B_STRIDE = T_len * V_T_STRIDE;
    const int STATE_BASE = (b * H_len + h) * (K_len * V_len);
    const int group_size = H_len / HK_len;
    const int hk = h / group_size;
    const int out_bh_base = b * T_len * H_len * V_len + h * V_len;

#if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
    const int K_CHUNKS = K_HEAD_DIM / (SUBGROUP_SIZE * 8);
    float8 h_state[V_BLOCK_SIZE][K_CHUNKS];
#else
    float h_state_f[V_BLOCK_SIZE][K_HEAD_DIM];
#endif

#if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
// 1. LOAD STATE BLOCK: 4 V-columns, 8 K-rows per lane
#    pragma unroll
    for (int row_chunk = 0; row_chunk < K_CHUNKS; row_chunk++) {
#    pragma unroll
        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            int curr_iv = start_iv + v_idx;
            float8 lane_state = (float8)(0.0f);
#    pragma unroll
            for (int j = 0; j < 8; j++) {
                int row_idx = lid * (K_HEAD_DIM / SUBGROUP_SIZE) + row_chunk * 8 + j;
                lane_state[j] = convert_float(initial_state[STATE_BASE + row_idx * V_len + curr_iv]);
            }
            h_state[v_idx][row_chunk] = lane_state;
        }
    }
#else
    if (lid == 0) {
        for (int k_idx = 0; k_idx < K_len; k_idx++) {
            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                h_state_f[v_idx][k_idx] = (curr_iv < V_len) ? convert_float(initial_state[STATE_BASE + k_idx * V_len + curr_iv]) : 0.0f;
            }
        }
    }
#endif

#if ROUND_STATE
    if (T_len <= 4) {
    for (int t = 0; t < T_len; t++) {
#if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
        // 2. LOAD COMMON TIMESTEP DATA
        int g_idx = (b * T_len + t) * H_len + h;
        float b_g = exp(convert_float(g[g_idx]));
        float b_beta = convert_float(beta[g_idx]);
        const int lane_k_base = lid * (K_HEAD_DIM / SUBGROUP_SIZE);

        int q_offset = b * Q_B_STRIDE + t * Q_T_STRIDE + (hk + query_offset) * K_len;
        int k_offset = b * K_B_STRIDE + t * K_T_STRIDE + (hk + key_offset) * K_len;
        int v_offset = b * V_B_STRIDE + t * V_T_STRIDE + (h + value_offset) * V_len;
        int out_offset = out_bh_base + t * H_len * V_len;
        float8 b_k[K_CHUNKS];
        float8 b_q[K_CHUNKS];

        FUNC(prepare_qk)(q, k, q_offset, k_offset, lane_k_base, b_q, b_k);

        // V load
        float4 b_v_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#    if (V_BLOCK_SIZE == 4)
        b_v_vec = FUNC(load_v4_as_float4)(v + v_offset + start_iv);
#    else
#        pragma unroll
        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            int curr_iv = start_iv + v_idx;
            b_v_vec[v_idx] = convert_float(v[v_offset + curr_iv]);
        }
#    endif

        // 3. RECURRENT UPDATE
        float4 dot_part_k_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dot_part_q_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);

        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            float dot_part_k = 0.0f;
#    pragma unroll
            for (int c = 0; c < K_CHUNKS; c++) {
                float8 s = h_state[v_idx][c] * (float8)(b_g);
                h_state[v_idx][c] = s;
                dot_part_k += FUNC(dot8_fma)(s, b_k[c]);
            }
            dot_part_k_vec[v_idx] = dot_part_k;
        }

        float4 h_k_vec = (float4)(sub_group_reduce_add(dot_part_k_vec.s0),
                                  sub_group_reduce_add(dot_part_k_vec.s1),
                                  sub_group_reduce_add(dot_part_k_vec.s2),
                                  sub_group_reduce_add(dot_part_k_vec.s3));

        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            float update_val = (b_v_vec[v_idx] - h_k_vec[v_idx]) * b_beta;
            float dot_part_q = 0.0f;
#    pragma unroll
            for (int c = 0; c < K_CHUNKS; c++) {
                float8 s = fma(b_k[c], (float8)(update_val), h_state[v_idx][c]);
                h_state[v_idx][c] = s;
                dot_part_q += FUNC(dot8_fma)(s, b_q[c]);
            }
            dot_part_q_vec[v_idx] = dot_part_q;
        }

        float4 b_output_vec = (float4)(sub_group_reduce_add(dot_part_q_vec.s0),
                                       sub_group_reduce_add(dot_part_q_vec.s1),
                                       sub_group_reduce_add(dot_part_q_vec.s2),
                                       sub_group_reduce_add(dot_part_q_vec.s3));

        if (lid == 0) {
            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                output[out_offset + curr_iv] = TO_OUTPUT_TYPE(b_output_vec[v_idx]);
            }
        }
#    if ROUND_STATE
        // Calls of up to 4 tokens match chained single-token calls bitwise;
        // round the state to its storage type between tokens.
        if (t + 1 < T_len) {
            for (int vi = 0; vi < V_BLOCK_SIZE; ++vi)
                for (int c = 0; c < K_CHUNKS; ++c)
                    for (int j = 0; j < 8; ++j)
                        h_state[vi][c][j] = FUNC(round_state)(h_state[vi][c][j]);
        }
#    endif
#else
        if (lid == 0) {
            int g_idx = (b * T_len + t) * H_len + h;
            float b_g = exp(convert_float(g[g_idx]));
            float b_beta = convert_float(beta[g_idx]);

            int q_offset = b * Q_B_STRIDE + t * Q_T_STRIDE + (hk + query_offset) * K_len;
            int k_offset = b * K_B_STRIDE + t * K_T_STRIDE + (hk + key_offset) * K_len;
            int v_offset = b * V_B_STRIDE + t * V_T_STRIDE + (h + value_offset) * V_len;
            int out_offset = out_bh_base + t * H_len * V_len;

            float k_scale = 1.0f;
            float q_scale = SCALE_FACTOR;
            FUNC(prepare_qk)(q, k, q_offset, k_offset, &k_scale, &q_scale);

            float k_norm[K_HEAD_DIM];
            float q_norm[K_HEAD_DIM];
            for (int k_idx = 0; k_idx < K_len; k_idx++) {
                k_norm[k_idx] = convert_float(k[k_offset + k_idx]) * k_scale;
                q_norm[k_idx] = convert_float(q[q_offset + k_idx]) * q_scale;
            }

            float4 b_v_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#    pragma unroll
            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                if (curr_iv < V_len)
                    b_v_vec[v_idx] = convert_float(v[v_offset + curr_iv]);
            }

            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                if (curr_iv >= V_len)
                    continue;

                float h_k = 0.0f;
                for (int k_idx = 0; k_idx < K_len; k_idx++) {
                    h_state_f[v_idx][k_idx] *= b_g;
                    h_k = fma(h_state_f[v_idx][k_idx], k_norm[k_idx], h_k);
                }

                float update_val = (b_v_vec[v_idx] - h_k) * b_beta;

                float b_output = 0.0f;
                for (int k_idx = 0; k_idx < K_len; k_idx++) {
                    h_state_f[v_idx][k_idx] += k_norm[k_idx] * update_val;
                    b_output = fma(h_state_f[v_idx][k_idx], q_norm[k_idx], b_output);
                }

                output[out_offset + curr_iv] = TO_OUTPUT_TYPE(b_output);
#    if ROUND_STATE
                // Calls of up to 4 tokens match chained single-token calls bitwise;
                // round the state to its storage type between tokens.
                if (t + 1 < T_len) {
                    for (int ki = 0; ki < K_len; ++ki)
                        h_state_f[v_idx][ki] = FUNC(round_state)(h_state_f[v_idx][ki]);
                }
#    endif
            }
        }
#endif
    }

    } else
#endif
    {
    for (int t = 0; t < T_len; t++) {
#if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
        // 2. LOAD COMMON TIMESTEP DATA
        int g_idx = (b * T_len + t) * H_len + h;
        float b_g = exp(convert_float(g[g_idx]));
        float b_beta = convert_float(beta[g_idx]);
        const int lane_k_base = lid * (K_HEAD_DIM / SUBGROUP_SIZE);

        int q_offset = b * Q_B_STRIDE + t * Q_T_STRIDE + (hk + query_offset) * K_len;
        int k_offset = b * K_B_STRIDE + t * K_T_STRIDE + (hk + key_offset) * K_len;
        int v_offset = b * V_B_STRIDE + t * V_T_STRIDE + (h + value_offset) * V_len;
        int out_offset = out_bh_base + t * H_len * V_len;
        float8 b_k[K_CHUNKS];
        float8 b_q[K_CHUNKS];

        FUNC(prepare_qk)(q, k, q_offset, k_offset, lane_k_base, b_q, b_k);

        // V load
        float4 b_v_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#    if (V_BLOCK_SIZE == 4)
        b_v_vec = FUNC(load_v4_as_float4)(v + v_offset + start_iv);
#    else
#        pragma unroll
        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            int curr_iv = start_iv + v_idx;
            b_v_vec[v_idx] = convert_float(v[v_offset + curr_iv]);
        }
#    endif

        // 3. RECURRENT UPDATE
        float4 dot_part_k_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
        float4 dot_part_q_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);

        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            float dot_part_k = 0.0f;
#    pragma unroll
            for (int c = 0; c < K_CHUNKS; c++) {
                float8 s = h_state[v_idx][c] * (float8)(b_g);
                h_state[v_idx][c] = s;
                dot_part_k += FUNC(dot8_fma)(s, b_k[c]);
            }
            dot_part_k_vec[v_idx] = dot_part_k;
        }

        float4 h_k_vec = (float4)(sub_group_reduce_add(dot_part_k_vec.s0),
                                  sub_group_reduce_add(dot_part_k_vec.s1),
                                  sub_group_reduce_add(dot_part_k_vec.s2),
                                  sub_group_reduce_add(dot_part_k_vec.s3));

        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            float update_val = (b_v_vec[v_idx] - h_k_vec[v_idx]) * b_beta;
            float dot_part_q = 0.0f;
#    pragma unroll
            for (int c = 0; c < K_CHUNKS; c++) {
                float8 s = fma(b_k[c], (float8)(update_val), h_state[v_idx][c]);
                h_state[v_idx][c] = s;
                dot_part_q += FUNC(dot8_fma)(s, b_q[c]);
            }
            dot_part_q_vec[v_idx] = dot_part_q;
        }

        float4 b_output_vec = (float4)(sub_group_reduce_add(dot_part_q_vec.s0),
                                       sub_group_reduce_add(dot_part_q_vec.s1),
                                       sub_group_reduce_add(dot_part_q_vec.s2),
                                       sub_group_reduce_add(dot_part_q_vec.s3));

        if (lid == 0) {
            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                output[out_offset + curr_iv] = TO_OUTPUT_TYPE(b_output_vec[v_idx]);
            }
        }
#else
        if (lid == 0) {
            int g_idx = (b * T_len + t) * H_len + h;
            float b_g = exp(convert_float(g[g_idx]));
            float b_beta = convert_float(beta[g_idx]);

            int q_offset = b * Q_B_STRIDE + t * Q_T_STRIDE + (hk + query_offset) * K_len;
            int k_offset = b * K_B_STRIDE + t * K_T_STRIDE + (hk + key_offset) * K_len;
            int v_offset = b * V_B_STRIDE + t * V_T_STRIDE + (h + value_offset) * V_len;
            int out_offset = out_bh_base + t * H_len * V_len;

            float k_scale = 1.0f;
            float q_scale = SCALE_FACTOR;
            FUNC(prepare_qk)(q, k, q_offset, k_offset, &k_scale, &q_scale);

            float k_norm[K_HEAD_DIM];
            float q_norm[K_HEAD_DIM];
            for (int k_idx = 0; k_idx < K_len; k_idx++) {
                k_norm[k_idx] = convert_float(k[k_offset + k_idx]) * k_scale;
                q_norm[k_idx] = convert_float(q[q_offset + k_idx]) * q_scale;
            }

            float4 b_v_vec = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#    pragma unroll
            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                if (curr_iv < V_len)
                    b_v_vec[v_idx] = convert_float(v[v_offset + curr_iv]);
            }

            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                if (curr_iv >= V_len)
                    continue;

                float h_k = 0.0f;
                for (int k_idx = 0; k_idx < K_len; k_idx++) {
                    h_state_f[v_idx][k_idx] *= b_g;
                    h_k = fma(h_state_f[v_idx][k_idx], k_norm[k_idx], h_k);
                }

                float update_val = (b_v_vec[v_idx] - h_k) * b_beta;

                float b_output = 0.0f;
                for (int k_idx = 0; k_idx < K_len; k_idx++) {
                    h_state_f[v_idx][k_idx] += k_norm[k_idx] * update_val;
                    b_output = fma(h_state_f[v_idx][k_idx], q_norm[k_idx], b_output);
                }

                output[out_offset + curr_iv] = TO_OUTPUT_TYPE(b_output);
            }
        }
#endif
    }

    }

#if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
// 4. WRITE BACK STATE BLOCK
#    pragma unroll
    for (int row_chunk = 0; row_chunk < K_CHUNKS; row_chunk++) {
#    pragma unroll
        for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
            int curr_iv = start_iv + v_idx;
#    pragma unroll
            for (int j = 0; j < 8; j++) {
                int row_idx = lid * (K_HEAD_DIM / SUBGROUP_SIZE) + row_chunk * 8 + j;
#    if OUTPUT_STATE
                output_state[STATE_BASE + row_idx * V_len + curr_iv] = (OUTPUT1_TYPE)(h_state[v_idx][row_chunk][j]);
#    else
                initial_state[STATE_BASE + row_idx * V_len + curr_iv] = (INPUT3_TYPE)(h_state[v_idx][row_chunk][j]);
#    endif
            }
        }
    }
#else
    if (lid == 0) {
        for (int k_idx = 0; k_idx < K_len; k_idx++) {
            for (int v_idx = 0; v_idx < V_BLOCK_SIZE; v_idx++) {
                int curr_iv = start_iv + v_idx;
                if (curr_iv >= V_len)
                    continue;
#    if OUTPUT_STATE
                output_state[STATE_BASE + k_idx * V_len + curr_iv] = (OUTPUT1_TYPE)(h_state_f[v_idx][k_idx]);
#    else
                initial_state[STATE_BASE + k_idx * V_len + curr_iv] = (INPUT3_TYPE)(h_state_f[v_idx][k_idx]);
#    endif
            }
        }
    }
#endif
}