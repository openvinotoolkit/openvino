// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/sub_group_shuffle.cl"

// The subgroups of a work group hold neighbouring V columns of one head and need the same q, k, g and beta. Those are read
// and normalized once per work group, TOKEN_BATCH tokens at a time, and shared through SLM with the V values and outputs.
// Lane i holds the K elements [i * K_LANE, (i + 1) * K_LANE).
#define K_LANE      (K_HEAD_DIM / SUBGROUP_SIZE)
#define V_GROUP     (V_BLOCK_SIZE * GROUP_SUBGROUPS)
#define LANE_K(row) ((row) * K_HEAD_DIM + lane_k_base)

#define LOAD_LANE(dst, src)                                               \
    unroll_for(int chunk = 0; chunk < K_LANE / 8; chunk++) {              \
        const float8 values = convert_float8(vload8(chunk, src));         \
        unroll_for(int i = 0; i < 8; i++) dst[chunk * 8 + i] = values[i]; \
    }

// Interleaves the V columns, because the additions of one dot product depend on each other.
#define DOT_K(result, update, state, factor)                                                               \
    unroll_for(int chunk = 0; chunk < K_LANE; chunk += 8) {                                                \
        float acc[V_BLOCK_SIZE];                                                                           \
        unroll_for(int i = chunk; i < chunk + 8; i++) {                                                    \
            unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) {                                                 \
                update;                                                                                    \
                acc[c] = i == chunk ? state[c][i] * factor[i] : fma(state[c][i], factor[i], acc[c]);       \
            }                                                                                              \
        }                                                                                                  \
        unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) result[c] = chunk == 0 ? acc[c] : result[c] + acc[c]; \
    }                                                                                                      \
    unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) result[c] = sub_group_reduce_add(result[c])

inline float FUNC(l2norm_scale)(const float* x, float eps) {
    float sum = 0.0f;
    unroll_for(int chunk = 0; chunk < K_LANE; chunk += 8) {
        float acc = x[chunk] * x[chunk];
        unroll_for(int i = chunk + 1; i < chunk + 8; i++) acc = fma(x[i], x[i], acc);
        sum += acc;
    }
    return rsqrt(sub_group_reduce_add(sum) + eps);
}

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(gated_delta_net_opt)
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
    __local float q_batch[TOKEN_BATCH * K_HEAD_DIM];
    __local float k_batch[TOKEN_BATCH * K_HEAD_DIM];
    __local float v_batch[TOKEN_BATCH * V_GROUP];
    __local float g_batch[TOKEN_BATCH];
    __local float beta_batch[TOKEN_BATCH];
    __local OUTPUT_TYPE output_batch[TOKEN_BATCH * V_GROUP];

    const int b = get_global_id(0);
    const int h = get_global_id(1);
    const int hk = h / (V_HEAD_NUM / K_HEAD_NUM);
    const int lid = get_sub_group_local_id();
    const int subgroup = get_sub_group_id();
    const int group_v = get_group_id(2) * V_GROUP;
    const int block_v = subgroup * V_BLOCK_SIZE;
    const int lane_k_base = lid * K_LANE;
    const int state_base = (b * V_HEAD_NUM + h) * (K_HEAD_DIM * V_HEAD_DIM) + lane_k_base * V_HEAD_DIM + group_v + block_v;
    const int out_stride = V_HEAD_NUM * V_HEAD_DIM;

    q += b * seq_len * q_t_stride + (hk + query_offset) * K_HEAD_DIM + lane_k_base;
    k += b * seq_len * k_t_stride + (hk + key_offset) * K_HEAD_DIM + lane_k_base;
    v += b * seq_len * v_t_stride + (h + value_offset) * V_HEAD_DIM + group_v;
    g += b * seq_len * V_HEAD_NUM + h;
    beta += b * seq_len * V_HEAD_NUM + h;
    output += b * seq_len * out_stride + h * V_HEAD_DIM + group_v;

    float state[V_BLOCK_SIZE][K_LANE];
    unroll_for(int i = 0; i < K_LANE; i++) {
        const MAKE_VECTOR_TYPE(float, V_BLOCK_SIZE) row =
            CAT(convert_float, V_BLOCK_SIZE)(CAT(vload, V_BLOCK_SIZE)(0, initial_state + state_base + i * V_HEAD_DIM));
        unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) state[c][i] = row[c];
    }

    for (int first = 0; first < seq_len; first += TOKEN_BATCH) {
        const int tokens = min(TOKEN_BATCH, seq_len - first);

        for (int t = subgroup; t < tokens; t += GROUP_SUBGROUPS) {
            float q_t[K_LANE];
            float k_t[K_LANE];
            LOAD_LANE(q_t, q + (first + t) * q_t_stride);
            LOAD_LANE(k_t, k + (first + t) * k_t_stride);
#if FUSE_QK_L2NORM
            const float q_scale = FUNC_CALL(l2norm_scale)(q_t, Q_L2_NORM_EPS) * SCALE_FACTOR;
            const float k_scale = FUNC_CALL(l2norm_scale)(k_t, K_L2_NORM_EPS);
#else
            const float q_scale = SCALE_FACTOR;
            const float k_scale = 1.0f;
#endif
            unroll_for(int i = 0; i < K_LANE; i++) {
                q_batch[LANE_K(t) + i] = q_t[i] * q_scale;
                k_batch[LANE_K(t) + i] = k_t[i] * k_scale;
            }
            for (int i = lid; i < V_GROUP; i += SUBGROUP_SIZE)
                v_batch[t * V_GROUP + i] = convert_float(v[(first + t) * v_t_stride + i]);
            if (lid == 0) {
                g_batch[t] = exp(convert_float(g[(first + t) * V_HEAD_NUM]));
                beta_batch[t] = convert_float(beta[(first + t) * V_HEAD_NUM]);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int t = 0; t < tokens; t++) {
            const float g_t = g_batch[t];
            const float beta_t = beta_batch[t];
            float q_t[K_LANE];
            float k_t[K_LANE];
            LOAD_LANE(q_t, q_batch + LANE_K(t));
            LOAD_LANE(k_t, k_batch + LANE_K(t));
            const MAKE_VECTOR_TYPE(float, V_BLOCK_SIZE) v_t = CAT(vload, V_BLOCK_SIZE)(0, v_batch + t * V_GROUP + block_v);

            float h_k[V_BLOCK_SIZE];
            DOT_K(h_k, state[c][i] *= g_t, state, k_t);
            float delta[V_BLOCK_SIZE];
            unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) delta[c] = (v_t[c] - h_k[c]) * beta_t;
            float out[V_BLOCK_SIZE];
            DOT_K(out, state[c][i] = fma(k_t[i], delta[c], state[c][i]), state, q_t);
            if (lid == 0) {
                unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) {
                    output_batch[t * V_GROUP + block_v + c] = TO_OUTPUT_TYPE(out[c]);
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        for (int t = subgroup; t < tokens; t += GROUP_SUBGROUPS) {
            for (int i = lid; i < V_GROUP; i += SUBGROUP_SIZE)
                output[(first + t) * out_stride + i] = output_batch[t * V_GROUP + i];
        }
    }

    unroll_for(int i = 0; i < K_LANE; i++) {
        unroll_for(int c = 0; c < V_BLOCK_SIZE; c++) {
#if OUTPUT_STATE
            output_state[state_base + i * V_HEAD_DIM + c] = (OUTPUT1_TYPE)(state[c][i]);
#else
            initial_state[state_base + i * V_HEAD_DIM + c] = (INPUT3_TYPE)(state[c][i]);
#endif
        }
    }
}
