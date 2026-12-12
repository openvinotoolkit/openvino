// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "include/batch_headers/common.cl"
#include "include/batch_headers/fetch_data.cl"
#    include "include/batch_headers/sub_group_block_read.cl"
#    include "include/batch_headers/sub_group_block_write.cl"
#    include "include/batch_headers/sub_group_shuffle.cl"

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

#    if (K_HEAD_DIM == 128 && (V_HEAD_DIM % V_BLOCK_SIZE == 0))
inline float8 FUNC(load_q8_as_float8)(const __global INPUT0_TYPE* p) {
#        if INPUT0_TYPE_SIZE == 2
    return convert_float8(vload8(0, (const __global half*)p));
#        elif INPUT0_TYPE_SIZE == 4
    return convert_float8(vload8(0, (const __global float*)p));
#        else
    float8 v = (float8)(0.0f);
#            pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = convert_float(p[i]);
    return v;
#        endif
}

inline float8 FUNC(load_k8_as_float8)(const __global INPUT1_TYPE* p) {
#        if INPUT1_TYPE_SIZE == 2
    return convert_float8(vload8(0, (const __global half*)p));
#        elif INPUT1_TYPE_SIZE == 4
    return convert_float8(vload8(0, (const __global float*)p));
#        else
    float8 v = (float8)(0.0f);
#            pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = convert_float(p[i]);
    return v;
#        endif
}

inline float4 FUNC(load_v4_as_float4)(const __global INPUT2_TYPE* p) {
#        if INPUT2_TYPE_SIZE == 2
    return convert_float4(vload4(0, (const __global half*)p));
#        elif INPUT2_TYPE_SIZE == 4
    return convert_float4(vload4(0, (const __global float*)p));
#        else
    float4 v = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#            pragma unroll
    for (int i = 0; i < 4; i++)
        v[i] = convert_float(p[i]);
    return v;
#        endif
}

inline void FUNC(
    prepare_qk)(const __global INPUT0_TYPE* q, const __global INPUT1_TYPE* k, size_t q_offset, size_t k_offset, int lane_k_base, float8* b_q, float8* b_k) {
    const int K_CHUNKS = K_HEAD_DIM / (SUBGROUP_SIZE * 8);
#            pragma unroll
    for (int c = 0; c < K_CHUNKS; c++) {
        int idx = lane_k_base + c * 8;
        float8 lane_k = FUNC(load_k8_as_float8)(k + k_offset + idx);
        float8 lane_q = FUNC(load_q8_as_float8)(q + q_offset + idx);
        b_k[c] = lane_k;
        b_q[c] = lane_q * (float8)(SCALE_FACTOR);
    }
}
#    else
inline void FUNC(prepare_qk)(float* k_scale, float* q_scale) {
    *k_scale = 1.0f;
    *q_scale = SCALE_FACTOR;
}
#    endif

REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(recurrent_gdn_cache_replay)(OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* q, const __global INPUT1_TYPE* k, const __global INPUT2_TYPE* v,
    const __global INPUT3_TYPE* state_in, const __global INPUT4_TYPE* g, const __global INPUT5_TYPE* beta,
    const __global INPUT6_TYPE* pending_k, const __global INPUT7_TYPE* pending_v,
    const __global INPUT8_TYPE* pending_gate, const __global INPUT9_TYPE* pending_beta,
    const __global INPUT10_TYPE* counts, const __global INPUT11_TYPE* commit_live,
    __global OUTPUT_TYPE* output, __global OUTPUT1_TYPE* state_out, int B, int T, int P) {
    const size_t group = get_group_id(0);
    const int lane = get_sub_group_local_id();
    const int value_blocks = (V_HEAD_DIM + V_BLOCK_SIZE - 1) / V_BLOCK_SIZE;
    if (group >= (size_t)B * V_HEAD_NUM * value_blocks) return;
    const int block = group % value_blocks;
    const int h = (group / value_blocks) % V_HEAD_NUM;
    const int b = group / (value_blocks * V_HEAD_NUM);
    const int replay = (int)clamp((long)counts[INPUT10_OFFSET + b], (long)0, (long)P);
    const bool keep = !commit_live[INPUT11_OFFSET];
#define LOAD_STATE(key, value) convert_float(state_in[INPUT3_GET_INDEX(b,h,value,key)])
#define STORE_STATE(key, value, s) state_out[OUTPUT1_GET_INDEX(b,h,value,key)] = (s)
#define PENDING_K(ki) convert_float(pending_k[INPUT6_GET_INDEX(b,t,hk,ki)])
#define PENDING_V(vi) convert_float(pending_v[INPUT7_GET_INDEX(b,t,h,vi)])
#define PENDING_GATE(gi) convert_float(pending_gate[INPUT8_GET_INDEX(b,t,h,gi)])
#define PENDING_BETA convert_float(pending_beta[INPUT9_GET_INDEX(b,t,h,0)])
    const int hk = GROUPED_HEADS ? h / (V_HEAD_NUM / K_HEAD_NUM) : h % K_HEAD_NUM;
    const int hq = GROUPED_HEADS ? h / (V_HEAD_NUM / Q_HEAD_NUM) : h % Q_HEAD_NUM;
    const int first_v = block * V_BLOCK_SIZE;
#define STORE_STATE_VECTOR() do { \
    for (int column = 0; column < V_BLOCK_SIZE; ++column) \
        for (int chunk = 0; chunk < K_CHUNKS; ++chunk) \
            for (int element = 0; element < 8; ++element) { \
                const int key_index = lane_k_base + chunk * 8 + element; \
                STORE_STATE(key_index, first_v + column, state[column][chunk][element]); \
            } \
} while (0)
#if K_HEAD_DIM == 128 && V_HEAD_DIM % V_BLOCK_SIZE == 0
    const int K_CHUNKS = K_HEAD_DIM / (SUBGROUP_SIZE * 8);
    const int lane_k_base = lane * (K_HEAD_DIM / SUBGROUP_SIZE);
    float8 state[V_BLOCK_SIZE][K_CHUNKS];
    for (int column = 0; column < V_BLOCK_SIZE; ++column)
        for (int chunk = 0; chunk < K_CHUNKS; ++chunk)
            for (int element = 0; element < 8; ++element)
                state[column][chunk][element] = LOAD_STATE(lane_k_base + chunk * 8 + element, first_v + column);
    for (int step = 0; step < replay + T; ++step) {
        const bool pending = step < replay;
        const int t = pending ? step : step - replay;
        if (!pending && t == 0 && keep) STORE_STATE_VECTOR();
        float8 key[K_CHUNKS], query[K_CHUNKS], decay[K_CHUNKS];
        float4 value;
        float beta_value;
        if (pending) {
            for (int chunk = 0; chunk < K_CHUNKS; ++chunk) {
                key[chunk] = convert_float8(vload8(0, pending_k + INPUT6_GET_INDEX(b,t,hk,lane_k_base + chunk * 8)));
                query[chunk] = (float8)(0.0f);
                for (int element = 0; element < 8; ++element) {
                    const int gi = GATE_DIM == 1 ? 0 : lane_k_base + chunk * 8 + element;
                    decay[chunk][element] = exp(PENDING_GATE(gi));
                }
            }
            value = convert_float4(vload4(0, pending_v + INPUT7_GET_INDEX(b,t,h,first_v)));
            beta_value = PENDING_BETA;
        } else {
            const size_t query_offset = INPUT0_GET_INDEX(b,t,hq,0), key_offset = INPUT1_GET_INDEX(b,t,hk,0);
            FUNC(prepare_qk)(q, k, query_offset, key_offset, lane_k_base, query, key);
            value = FUNC(load_v4_as_float4)(v + INPUT2_GET_INDEX(b,t,h,first_v));
            beta_value = convert_float(beta[INPUT5_GET_INDEX(b,t,h,0)]);
            for (int chunk = 0; chunk < K_CHUNKS; ++chunk)
                for (int element = 0; element < 8; ++element) {
                    const int gi = GATE_DIM == 1 ? 0 : lane_k_base + chunk * 8 + element;
                    decay[chunk][element] = exp(convert_float(g[INPUT4_GET_INDEX(b,t,h,gi)]));
                }
        }
        float4 dot = (float4)(0.0f);
        for (int column = 0; column < V_BLOCK_SIZE; ++column)
            for (int chunk = 0; chunk < K_CHUNKS; ++chunk) {
                state[column][chunk] *= decay[chunk];
                dot[column] += FUNC(dot8_fma)(state[column][chunk], key[chunk]);
            }
        for (int column = 0; column < V_BLOCK_SIZE; ++column) dot[column] = sub_group_reduce_add(dot[column]);
        const float4 delta = (value - dot) * beta_value;
        float4 result = (float4)(0.0f);
        for (int column = 0; column < V_BLOCK_SIZE; ++column)
            for (int chunk = 0; chunk < K_CHUNKS; ++chunk) {
                state[column][chunk] = fma(key[chunk], (float8)(delta[column]), state[column][chunk]);
                if (!pending) result[column] += FUNC(dot8_fma)(state[column][chunk], query[chunk]);
            }
        if (!pending) {
            for (int column = 0; column < V_BLOCK_SIZE; ++column) result[column] = sub_group_reduce_add(result[column]);
            if (lane == 0) for (int column = 0; column < V_BLOCK_SIZE; ++column)
                output[OUTPUT_GET_INDEX(b,t,h,first_v + column)] = TO_OUTPUT_TYPE(result[column]);
        }
    }
    if (!keep || T == 0) STORE_STATE_VECTOR();
#else
    if (lane != 0) return;
    float state[V_BLOCK_SIZE][K_HEAD_DIM];
    for (int column = 0; column < V_BLOCK_SIZE; ++column)
        for (int ki = 0; ki < K_HEAD_DIM; ++ki)
            state[column][ki] = first_v + column < V_HEAD_DIM ? LOAD_STATE(ki,first_v + column) : 0.0f;
    for (int step = 0; step < replay + T; ++step) {
        const bool pending = step < replay;
        const int t = pending ? step : step - replay;
        if (!pending && t == 0 && keep)
            for (int column = 0; column < V_BLOCK_SIZE && first_v + column < V_HEAD_DIM; ++column)
                for (int ki = 0; ki < K_HEAD_DIM; ++ki)
                    STORE_STATE(ki, first_v + column, state[column][ki]);
        float key[K_HEAD_DIM], query[K_HEAD_DIM], decay[K_HEAD_DIM];
        float key_scale = 1.0f, query_scale = SCALE_FACTOR;
        if (!pending) FUNC(prepare_qk)(&key_scale, &query_scale);
        for (int ki = 0; ki < K_HEAD_DIM; ++ki) {
            key[ki] = pending ? PENDING_K(ki) : convert_float(k[INPUT1_GET_INDEX(b,t,hk,ki)]) * key_scale;
            query[ki] = pending ? 0.0f : convert_float(q[INPUT0_GET_INDEX(b,t,hq,ki)]) * query_scale;
            const int gi = GATE_DIM == 1 ? 0 : ki;
            const float gate = pending ? PENDING_GATE(gi) : convert_float(g[INPUT4_GET_INDEX(b,t,h,gi)]);
            decay[ki] = exp(gate);
        }
        const float beta_value = pending ? PENDING_BETA : convert_float(beta[INPUT5_GET_INDEX(b,t,h,0)]);
        for (int column = 0; column < V_BLOCK_SIZE && first_v + column < V_HEAD_DIM; ++column) {
            const int vi = first_v + column;
            const float value = pending ? PENDING_V(vi) : convert_float(v[INPUT2_GET_INDEX(b,t,h,vi)]);
            float dot = 0.0f;
            for (int ki = 0; ki < K_HEAD_DIM; ++ki) { state[column][ki] *= decay[ki]; dot = fma(state[column][ki],key[ki],dot); }
            const float delta = (value - dot) * beta_value;
            float result = 0.0f;
            for (int ki = 0; ki < K_HEAD_DIM; ++ki) { state[column][ki] = fma(key[ki],delta,state[column][ki]); if (!pending) result = fma(state[column][ki],query[ki],result); }
            if (!pending) {
                output[OUTPUT_GET_INDEX(b,t,h,vi)] = TO_OUTPUT_TYPE(result);
            }
        }
    }
    if (!keep || T == 0)
        for (int column = 0; column < V_BLOCK_SIZE && first_v + column < V_HEAD_DIM; ++column)
            for (int ki = 0; ki < K_HEAD_DIM; ++ki)
                STORE_STATE(ki, first_v + column, state[column][ki]);
#endif
}
