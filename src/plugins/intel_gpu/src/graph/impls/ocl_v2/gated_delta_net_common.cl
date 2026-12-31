// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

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
#endif
