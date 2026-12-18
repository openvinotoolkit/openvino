// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/fetch_utils.cl"
#include "include/batch_headers/bf16_utils.cl"

#define INPUT_VEC_TYPE  MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE)
#define OUTPUT_VEC_TYPE MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE)

#define UNPACK_FLOAT_VEC_1(outputv, input1, input2) \
    outputv.s0 = convert_float(input1.s0);          \
    outputv.s1 = convert_float(input1.s2);          \
    outputv.s2 = convert_float(input1.s4);          \
    outputv.s3 = convert_float(input1.s6);          \
    outputv.s4 = convert_float(input2.s0);          \
    outputv.s5 = convert_float(input2.s2);          \
    outputv.s6 = convert_float(input2.s4);          \
    outputv.s7 = convert_float(input2.s6);

#define UNPACK_FLOAT_VEC_2(outputv, input1, input2) \
    outputv.s0 = convert_float(input1.s1);          \
    outputv.s1 = convert_float(input1.s3);          \
    outputv.s2 = convert_float(input1.s5);          \
    outputv.s3 = convert_float(input1.s7);          \
    outputv.s4 = convert_float(input2.s1);          \
    outputv.s5 = convert_float(input2.s3);          \
    outputv.s6 = convert_float(input2.s5);          \
    outputv.s7 = convert_float(input2.s7);

#define UNPACK_HALF_VEC_1(outputv, input1)  \
    outputv.s0 = convert_float(input1[0]);  \
    outputv.s1 = convert_float(input1[2]);  \
    outputv.s2 = convert_float(input1[4]);  \
    outputv.s3 = convert_float(input1[6]);  \
    outputv.s4 = convert_float(input1[8]);  \
    outputv.s5 = convert_float(input1[10]); \
    outputv.s6 = convert_float(input1[12]); \
    outputv.s7 = convert_float(input1[14]);

#define UNPACK_HALF_VEC_2(outputv, input1)  \
    outputv.s0 = convert_float(input1[1]);  \
    outputv.s1 = convert_float(input1[3]);  \
    outputv.s2 = convert_float(input1[5]);  \
    outputv.s3 = convert_float(input1[7]);  \
    outputv.s4 = convert_float(input1[9]);  \
    outputv.s5 = convert_float(input1[11]); \
    outputv.s6 = convert_float(input1[13]); \
    outputv.s7 = convert_float(input1[15]);

#define UNPACK_HALF16_VEC_1(outputv, input1, input2) \
    outputv = (half16)(input1[0],                    \
                       input1[2],                    \
                       input1[4],                    \
                       input1[6],                    \
                       input1[8],                    \
                       input1[10],                   \
                       input1[12],                   \
                       input1[14],                   \
                       input2[0],                    \
                       input2[2],                    \
                       input2[4],                    \
                       input2[6],                    \
                       input2[8],                    \
                       input2[10],                   \
                       input2[12],                   \
                       input2[14]);

#define UNPACK_HALF16_VEC_2(outputv, input1, input2) \
    outputv = (half16)(input1[1],                    \
                       input1[3],                    \
                       input1[5],                    \
                       input1[7],                    \
                       input1[9],                    \
                       input1[11],                   \
                       input1[13],                   \
                       input1[15],                   \
                       input2[1],                    \
                       input2[3],                    \
                       input2[5],                    \
                       input2[7],                    \
                       input2[9],                    \
                       input2[11],                   \
                       input2[13],                   \
                       input2[15]);

#define PACK_HALF16_VEC_1(outputv, input1, input2) \
    outputv = (half16)(input1[0],                  \
                       input2[0],                  \
                       input1[1],                  \
                       input2[1],                  \
                       input1[2],                  \
                       input2[2],                  \
                       input1[3],                  \
                       input2[3],                  \
                       input1[4],                  \
                       input2[4],                  \
                       input1[5],                  \
                       input2[5],                  \
                       input1[6],                  \
                       input2[6],                  \
                       input1[7],                  \
                       input2[7]);

#define PACK_HALF16_VEC_2(outputv, input1, input2) \
    outputv = (half16)(input1[8],                  \
                       input2[8],                  \
                       input1[9],                  \
                       input2[9],                  \
                       input1[10],                 \
                       input2[10],                 \
                       input1[11],                 \
                       input2[11],                 \
                       input1[12],                 \
                       input2[12],                 \
                       input1[13],                 \
                       input2[13],                 \
                       input1[14],                 \
                       input2[14],                 \
                       input1[15],                 \
                       input2[15]);

// BF16 (ushort) vector unpack: decode one ushort16 -> float16 (CONVERT_AS_BFLOAT16_FLOAT),
// then take even (pair real) / odd (pair imag) lanes as float8.
#define UNPACK_BF16_VEC_1(outputv, input1) \
    do { float16 _bf16u1 = CONVERT_AS_BFLOAT16_FLOAT(input1, 16); \
         outputv = (float8)(_bf16u1[0], _bf16u1[2], _bf16u1[4], _bf16u1[6], _bf16u1[8], _bf16u1[10], _bf16u1[12], _bf16u1[14]); } while (0)
#define UNPACK_BF16_VEC_2(outputv, input1) \
    do { float16 _bf16u2 = CONVERT_AS_BFLOAT16_FLOAT(input1, 16); \
         outputv = (float8)(_bf16u2[1], _bf16u2[3], _bf16u2[5], _bf16u2[7], _bf16u2[9], _bf16u2[11], _bf16u2[13], _bf16u2[15]); } while (0)

// BF16 two-vector unpack for 16 complex pairs (32 elements): even/odd lanes across both vectors.
#define UNPACK_BF1616_VEC_1(outputv, input1, input2) \
    do { float16 _bf16a1 = CONVERT_AS_BFLOAT16_FLOAT(input1, 16); \
         float16 _bf16b1 = CONVERT_AS_BFLOAT16_FLOAT(input2, 16); \
         outputv = (float16)(_bf16a1[0], _bf16a1[2], _bf16a1[4], _bf16a1[6], _bf16a1[8], _bf16a1[10], _bf16a1[12], _bf16a1[14], \
                             _bf16b1[0], _bf16b1[2], _bf16b1[4], _bf16b1[6], _bf16b1[8], _bf16b1[10], _bf16b1[12], _bf16b1[14]); } while (0)
#define UNPACK_BF1616_VEC_2(outputv, input1, input2) \
    do { float16 _bf16a2 = CONVERT_AS_BFLOAT16_FLOAT(input1, 16); \
         float16 _bf16b2 = CONVERT_AS_BFLOAT16_FLOAT(input2, 16); \
         outputv = (float16)(_bf16a2[1], _bf16a2[3], _bf16a2[5], _bf16a2[7], _bf16a2[9], _bf16a2[11], _bf16a2[13], _bf16a2[15], \
                             _bf16b2[1], _bf16b2[3], _bf16b2[5], _bf16b2[7], _bf16b2[9], _bf16b2[11], _bf16b2[13], _bf16b2[15]); } while (0)

// BF16 pack: interleave 8 real/imag pairs and encode float16 -> ushort16.
#define PACK_BF1616_VEC_1(outputv, input1, input2) \
    do { float16 _bf16p1 = (float16)(input1[0], input2[0], input1[1], input2[1], input1[2], input2[2], \
                                     input1[3], input2[3], input1[4], input2[4], input1[5], input2[5], \
                                     input1[6], input2[6], input1[7], input2[7]); \
         outputv = CONVERT_BFLOAT16_AS_USHORT(_bf16p1, 16); } while (0)
#define PACK_BF1616_VEC_2(outputv, input1, input2) \
    do { float16 _bf16p2 = (float16)(input1[8], input2[8], input1[9], input2[9], input1[10], input2[10], \
                                     input1[11], input2[11], input1[12], input2[12], input1[13], input2[13], \
                                     input1[14], input2[14], input1[15], input2[15]); \
         outputv = CONVERT_BFLOAT16_AS_USHORT(_bf16p2, 16); } while (0)

#ifdef ENABLE_IO_COPY
// Copies the unrotated tail channels [ROTARY_NDIMS, HEAD_SIZE) of one head. The ROPE_TAIL_WORKERS work items that share
// the same (b, h, p) take VEC_SIZE-wide chunks of the tail round-robin; a trailing partial chunk is copied element-wise.
#define ROPE_TAIL_LEN     (HEAD_SIZE - ROTARY_NDIMS)
#define ROPE_TAIL_WORKERS (HALF_ROTARY_NDIMS / VEC_SIZE)
#if VEC_SIZE > 1 && !defined(IO_COPY_CONVERT)
#define ROPE_COPY_TAIL(lane, in_base, out_base)                                                                      \
    for (uint _tc = (lane) * VEC_SIZE; _tc + VEC_SIZE <= ROPE_TAIL_LEN; _tc += ROPE_TAIL_WORKERS * VEC_SIZE) {       \
        CAT(vstore, VEC_SIZE)(CAT(vload, VEC_SIZE)(0, input + (in_base) + ROTARY_NDIMS + _tc), 0,                    \
                              output + (out_base) + ROTARY_NDIMS + _tc);                                             \
    }                                                                                                                \
    for (uint _ti = ROPE_TAIL_LEN / VEC_SIZE * VEC_SIZE + (lane); _ti < ROPE_TAIL_LEN; _ti += ROPE_TAIL_WORKERS) {   \
        output[(out_base) + ROTARY_NDIMS + _ti] = input[(in_base) + ROTARY_NDIMS + _ti];                             \
    }
#else
#ifdef IO_COPY_CONVERT
#define ROPE_TAIL_ELEMENT(src) TO_OUTPUT_TYPE(DECODE_INPUT0_COMPUTE_TYPE(src))
#else
#define ROPE_TAIL_ELEMENT(src) (src)
#endif
#define ROPE_COPY_TAIL(lane, in_base, out_base)                                                                      \
    for (uint _ti = (lane); _ti < ROPE_TAIL_LEN; _ti += ROPE_TAIL_WORKERS) {                                         \
        output[(out_base) + ROTARY_NDIMS + _ti] = ROPE_TAIL_ELEMENT(input[(in_base) + ROTARY_NDIMS + _ti]);          \
    }
#endif
#else
#define ROPE_COPY_TAIL(lane, in_base, out_base)
#endif

#ifdef CHATGLM
KERNEL(rope_opt)(
    OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* input,
#ifdef USE_ROPE_CACHE
    const __global INPUT1_TYPE* cos_sin,
#else
    const __global INPUT1_TYPE* cos,
    const __global INPUT2_TYPE* sin,
#endif
    __global OUTPUT_TYPE* output) {
#if VEC_SIZE != 1 && VEC_SIZE != 8 && VEC_SIZE != 16
#   error "rope_opt.cl - VEC_SIZE must be one of {1, 8, 16}"
#endif

#ifdef SUPPORT_2D_ROPE
    const uint p = get_global_id(0) / HEAD_COUNT;
    const uint h = get_global_id(0) % HEAD_COUNT;
    const uint b = get_global_id(1);   // sequence length
    const uint rf = get_global_id(2);  // max(HALF_ROTARY_NDIMS, HEAD_SIZE - ROTARY_NDIMS)
    uint output_idx = OUTPUT_GET_INDEX(p, h, b, 0);
#else
    const uint p = get_global_id(0);
    const uint b = get_global_id(1);
    const uint h = (uint)get_global_id(2) % HEAD_COUNT;
    const uint rf = (uint)get_global_id(2) / HEAD_COUNT;
    uint output_idx = OUTPUT_GET_INDEX(p, b, h, 0);
#endif

    uint r = rf < HALF_ROTARY_NDIMS ? rf * 2 * VEC_SIZE : 0;
    uint f = rf < HEAD_SIZE - ROTARY_NDIMS ? rf * 2 * VEC_SIZE : 0;

    uint input_idx = INPUT0_GET_INDEX(p, b, h * HEAD_SIZE, 0);
#ifdef ENABLE_SLICE
    input_idx += SLICED_FROM_START;
#endif

    uint cos_sin_p = p < INPUT1_BATCH_NUM ? p : 0;
    uint cos_sin_b = b < INPUT1_FEATURE_NUM ? b : 0;
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_p, cos_sin_b, 0, 0);
#if !defined(USE_ROPE_CACHE)
    uint cos_sin_r = r >> 1;
#endif

#if VEC_SIZE == 1
    #ifdef USE_ROPE_CACHE
    float cosv = DECODE_INPUT1_COMPUTE_TYPE(cos_sin[cos_sin_idx + r]);
    float sinv = DECODE_INPUT1_COMPUTE_TYPE(cos_sin[cos_sin_idx + r + 1]);
    #else
    float cosv = DECODE_INPUT1_COMPUTE_TYPE(cos[cos_sin_idx + cos_sin_r]);
    float sinv = DECODE_INPUT2_COMPUTE_TYPE(sin[cos_sin_idx + cos_sin_r]);
    #endif

    float in1 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r]);
    float in2 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r + 1]);

    output[output_idx + r] = TO_OUTPUT_TYPE(cosv * in1 - sinv * in2);
    output[output_idx + r + 1] = TO_OUTPUT_TYPE(sinv * in1 + cosv * in2);

    #ifdef ENABLE_IO_COPY
        output[output_idx + ROTARY_NDIMS + f] = input[input_idx + ROTARY_NDIMS + f];
        output[output_idx + ROTARY_NDIMS + f + 1] = input[input_idx + ROTARY_NDIMS + f + 1];
    #endif
#elif VEC_SIZE == 8
    INPUT_VEC_TYPE inv1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE inv2 = *(INPUT_VEC_TYPE*)(input + input_idx + r + VEC_SIZE);

    float8 in1, in2;
    UNPACK_FLOAT_VEC_1(in1, inv1, inv2);
    UNPACK_FLOAT_VEC_2(in2, inv1, inv2);
    #ifdef USE_ROPE_CACHE
    INPUT_VEC_TYPE cossinv1 = *(INPUT_VEC_TYPE*)(cos_sin + cos_sin_idx + r);
    INPUT_VEC_TYPE cossinv2 = *(INPUT_VEC_TYPE*)(cos_sin + cos_sin_idx + r + VEC_SIZE);
    float8 cosv, sinv;
    UNPACK_FLOAT_VEC_1(cosv, cossinv1, cossinv2);
    UNPACK_FLOAT_VEC_2(sinv, cossinv1, cossinv2);
    #else
    INPUT_VEC_TYPE cosvv = *(INPUT_VEC_TYPE*)(cos + cos_sin_idx + cos_sin_r);
    INPUT_VEC_TYPE sinvv = *(INPUT_VEC_TYPE*)(sin + cos_sin_idx + cos_sin_r);
    float8 cosv = convert_float8(cosvv);
    float8 sinv = convert_float8(sinvv);
    #endif
    float8 out1 = cosv * in1 - sinv * in2;
    float8 out2 = sinv * in1 + cosv * in2;

    *(float8*)(output + output_idx + r) =
        (float8)(out1.s0, out2.s0, out1.s1, out2.s1, out1.s2, out2.s2, out1.s3, out2.s3);
    *(float8*)(output + output_idx + r + VEC_SIZE) =
        (float8)(out1.s4, out2.s4, out1.s5, out2.s5, out1.s6, out2.s6, out1.s7, out2.s7);

    #ifdef ENABLE_IO_COPY
        *(float8*)(output + output_idx + ROTARY_NDIMS + f) = *(float8*)(input + input_idx + ROTARY_NDIMS + f);
        *(float8*)(output + output_idx + ROTARY_NDIMS + f + VEC_SIZE) =
        *(float8*)(input + input_idx + ROTARY_NDIMS + f + VEC_SIZE);
    #endif
#elif VEC_SIZE == 16
    unroll_for(int i = 0; i < 2; i += 1) {
        INPUT_VEC_TYPE inv = *(INPUT_VEC_TYPE*)(input + input_idx + r + i * VEC_SIZE);
        float8 in1, in2;
        #if INPUT0_IS_BF16
        UNPACK_BF16_VEC_1(in1, inv);
        UNPACK_BF16_VEC_2(in2, inv);
        #else
        UNPACK_HALF_VEC_1(in1, inv);
        UNPACK_HALF_VEC_2(in2, inv);
        #endif
    #ifdef USE_ROPE_CACHE
        INPUT_VEC_TYPE cossinv = *(INPUT_VEC_TYPE*)(cos_sin + cos_sin_idx + r + i * VEC_SIZE);
        float8 cosv, sinv;
        #if INPUT0_IS_BF16
        UNPACK_BF16_VEC_1(cosv, cossinv);
        UNPACK_BF16_VEC_2(sinv, cossinv);
        #else
        UNPACK_HALF_VEC_1(cosv, cossinv);
        UNPACK_HALF_VEC_2(sinv, cossinv);
        #endif
    #else
        MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) cosvv = *(MAKE_VECTOR_TYPE(INPUT0_TYPE, 8)*)(cos + cos_sin_idx + cos_sin_r + i * 8);
        MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) sinvv = *(MAKE_VECTOR_TYPE(INPUT0_TYPE, 8)*)(sin + cos_sin_idx + cos_sin_r + i * 8);
        #if INPUT0_IS_BF16
        float8 cosv = CONVERT_AS_BFLOAT16_FLOAT(cosvv, 8);
        float8 sinv = CONVERT_AS_BFLOAT16_FLOAT(sinvv, 8);
        #else
        float8 cosv = convert_float8(cosvv);
        float8 sinv = convert_float8(sinvv);
        #endif
    #endif
        float8 out1 = cosv * in1 - sinv * in2;
        float8 out2 = sinv * in1 + cosv * in2;

        unroll_for(int j = 0; j < 8; j += 1) {
            output[output_idx + r + i * VEC_SIZE + 2 * j] = TO_OUTPUT_TYPE(out1[j]);
            output[output_idx + r + i * VEC_SIZE + 2 * j + 1] = TO_OUTPUT_TYPE(out2[j]);
        }
    }
    #ifdef ENABLE_IO_COPY
        *(float8*)(output + output_idx + ROTARY_NDIMS + f) = *(float8*)(input + input_idx + ROTARY_NDIMS + f);
        *(float8*)(output + output_idx + ROTARY_NDIMS + f + VEC_SIZE) =
            *(float8*)(input + input_idx + ROTARY_NDIMS + f + VEC_SIZE);
    #endif
#endif
}
#endif

#ifdef QWEN
KERNEL(rope_opt)(
    OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* cos,
    const __global INPUT2_TYPE* sin,
#ifdef ENABLE_GATHER
    const __global INPUT3_TYPE* gather,
#endif
    __global OUTPUT_TYPE* output) {
    const uint b = get_global_id(0);
    const uint p = get_global_id(1);
    const uint h = (uint)get_global_id(2) * VEC_SIZE / HALF_ROTARY_NDIMS;
    const uint r = ((uint)get_global_id(2) * VEC_SIZE) % HALF_ROTARY_NDIMS;

    uint input_idx = INPUT0_GET_INDEX(b, p, h * HEAD_SIZE, 0);
#ifdef ENABLE_SLICE
    input_idx += SLICED_FROM_START;
#endif

    uint cos_sin_b = b < INPUT1_BATCH_NUM ? b : 0;
#ifdef ENABLE_GATHER
    uint gather_b = b < INPUT3_BATCH_NUM ? b : 0;
    #if GATHER_RANK == 4
        uint gather_h = h < INPUT3_FEATURE_NUM ? h : 0;
        uint gather_p = p < INPUT3_SIZE_Y ? p : 0;
        uint gather_idx = INPUT3_GET_INDEX(gather_b, gather_h, gather_p, 0);
    #else
        uint gather_p = p < INPUT3_FEATURE_NUM ? p : 0;
        uint gather_idx = INPUT3_GET_INDEX(gather_b, gather_p, 0, 0);
    #endif
    uint cos_sin_p = gather[gather_idx];
#else
    uint cos_sin_p = p + INPUT1_FEATURE_NUM - INPUT0_FEATURE_NUM < INPUT1_FEATURE_NUM
                         ? p + INPUT1_FEATURE_NUM - INPUT0_FEATURE_NUM
                         : 0;
#endif
    uint cos_sin_h = h < INPUT1_SIZE_Y ? h : 0;

#ifndef SIN_COS_HAVE_DYNAMIC_PADDINGS
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_p, cos_sin_h, 0);

    uint cos_idx = cos_sin_idx;
    uint sin_idx = cos_sin_idx;
#else
    uint cos_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_p, cos_sin_h, 0);
    uint sin_idx = INPUT2_GET_INDEX(cos_sin_b, cos_sin_p, cos_sin_h, 0);
#endif

    uint output_idx = OUTPUT_GET_INDEX(b, p, h, 0);

#if VEC_SIZE == 1
    float in1 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r]);
    float in2 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + HALF_ROTARY_NDIMS + r]);

    output[output_idx + r] = TO_OUTPUT_TYPE(DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + r]) * in1 - DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + r]) * in2);

    output[output_idx + HALF_ROTARY_NDIMS + r] =
        TO_OUTPUT_TYPE(DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + HALF_ROTARY_NDIMS + r]) * in2 + DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + HALF_ROTARY_NDIMS + r]) * in1);
#else
    INPUT_VEC_TYPE in1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE in2 = *(INPUT_VEC_TYPE*)(input + input_idx + HALF_ROTARY_NDIMS + r);
    INPUT_VEC_TYPE cos1 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r);
    INPUT_VEC_TYPE cos2 = *(INPUT_VEC_TYPE*)(cos + cos_idx + HALF_ROTARY_NDIMS + r);
    INPUT_VEC_TYPE sin1 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r);
    INPUT_VEC_TYPE sin2 = *(INPUT_VEC_TYPE*)(sin + sin_idx + HALF_ROTARY_NDIMS + r);

    #if INPUT0_IS_BF16
    MAKE_VECTOR_TYPE(float, VEC_SIZE) din1 = CONVERT_AS_BFLOAT16_FLOAT(in1, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) din2 = CONVERT_AS_BFLOAT16_FLOAT(in2, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dcos1 = CONVERT_AS_BFLOAT16_FLOAT(cos1, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dcos2 = CONVERT_AS_BFLOAT16_FLOAT(cos2, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dsin1 = CONVERT_AS_BFLOAT16_FLOAT(sin1, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dsin2 = CONVERT_AS_BFLOAT16_FLOAT(sin2, VEC_SIZE);

    MAKE_VECTOR_TYPE(float, VEC_SIZE) out1 = dcos1 * din1 - dsin1 * din2;
    MAKE_VECTOR_TYPE(float, VEC_SIZE) out2 = dcos2 * din2 + dsin2 * din1;

    *(INPUT_VEC_TYPE*)(output + output_idx + r) = CONVERT_BFLOAT16_AS_USHORT(out1, VEC_SIZE);
    *(INPUT_VEC_TYPE*)(output + output_idx + HALF_ROTARY_NDIMS + r) = CONVERT_BFLOAT16_AS_USHORT(out2, VEC_SIZE);
    #else
    OUTPUT_VEC_TYPE out1 = cos1 * in1 - sin1 * in2;
    OUTPUT_VEC_TYPE out2 = cos2 * in2 + sin2 * in1;

    *(OUTPUT_VEC_TYPE*)(output + output_idx + r) = out1;
    *(OUTPUT_VEC_TYPE*)(output + output_idx + HALF_ROTARY_NDIMS + r) = out2;
    #endif
#endif

    ROPE_COPY_TAIL(r / VEC_SIZE, input_idx, output_idx)
}
#endif

#ifdef RotateHalf
#ifdef RMS_SUB_GROUP_SIZE
// A workgroup is one sub-group that holds whole heads (see the dispatch in rope_opt.cpp).
REQD_SUB_GROUP_SIZE(RMS_SUB_GROUP_SIZE)
#endif
KERNEL(rope_opt)
(OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* input,
 const __global INPUT1_TYPE* cos,
 const __global INPUT2_TYPE* sin,
#ifdef ENABLE_GATHER
 const __global INPUT3_TYPE* gather,
#endif
#ifdef FUSE_RMS_NORM
 const __global INPUT3_TYPE* gamma,
#endif
 __global OUTPUT_TYPE* output) {
#ifdef REVERSED_GWS
    const uint b = get_global_id(2);
    const uint h = get_global_id(1);
    const uint p = ((uint)get_global_id(0) * VEC_SIZE) / HALF_ROTARY_NDIMS;
    const uint r = ((uint)get_global_id(0) * VEC_SIZE) % HALF_ROTARY_NDIMS;
#else
    const uint b = get_global_id(0);
    const uint h = get_global_id(1);
    const uint p = ((uint)get_global_id(2) * VEC_SIZE) / HALF_ROTARY_NDIMS;
    const uint r = ((uint)get_global_id(2) * VEC_SIZE) % HALF_ROTARY_NDIMS;
#endif

#if ENABLE_TRANSPOSE
    uint input_idx = INPUT0_GET_INDEX(b, p, h, 0);
#else
    uint input_idx = INPUT0_GET_INDEX(b, h, p, 0);
    #ifdef ENABLE_SLICE
        input_idx += SLICED_FROM_START;
    #endif
#endif
uint cos_sin_p = p;
#ifdef ENABLE_GATHER
    uint gather_b = b < INPUT3_BATCH_NUM ? b : 0;
    #if GATHER_RANK == 4
        uint gather_h = h < INPUT3_FEATURE_NUM ? h : 0;
        uint gather_p = p < INPUT3_SIZE_Y ? p : 0;
        uint gather_idx = INPUT3_GET_INDEX(gather_b, gather_h, gather_p, 0);
    #else
        uint gather_p = p < INPUT3_FEATURE_NUM ? p : 0;
        uint gather_idx = INPUT3_GET_INDEX(gather_b, gather_p, 0, 0);
    #endif
    cos_sin_p = gather[gather_idx];
#endif

#if INPUT1_DIMS == 4 && INPUT2_DIMS == 4
    uint cos_sin_b = b < INPUT1_BATCH_NUM ? b : 0;
    uint cos_sin_h = h < INPUT1_FEATURE_NUM ? h : 0;
    cos_sin_p = cos_sin_p < INPUT1_SIZE_Y ? cos_sin_p : 0;

#ifndef SIN_COS_HAVE_DYNAMIC_PADDINGS
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_h, cos_sin_p, 0);

    uint cos_idx = cos_sin_idx;
    uint sin_idx = cos_sin_idx;
#else
    uint cos_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_h, cos_sin_p, 0);
    uint sin_idx = INPUT2_GET_INDEX(cos_sin_b, cos_sin_h, cos_sin_p, 0);
#endif
#elif INPUT1_DIMS == 2 && INPUT2_DIMS == 2
    uint cos_sin_b = 0;
    uint cos_sin_h = 0;
    cos_sin_p = cos_sin_p < INPUT1_BATCH_NUM ? cos_sin_p : 0;

#ifndef SIN_COS_HAVE_DYNAMIC_PADDINGS
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_p, 0, 0, 0);

    uint cos_idx = cos_sin_idx;
    uint sin_idx = cos_sin_idx;
#else
    uint cos_idx = INPUT1_GET_INDEX(cos_sin_p, 0, 0, 0);
    uint sin_idx = INPUT2_GET_INDEX(cos_sin_p, 0, 0, 0);
#endif
#elif INPUT1_DIMS == 3 && INPUT2_DIMS == 3
    uint cos_sin_b = b < INPUT1_BATCH_NUM ? b : 0;
    uint cos_sin_h = h < INPUT1_FEATURE_NUM ? h : 0;
#ifndef SIN_COS_HAVE_DYNAMIC_PADDINGS
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_h, 0, 0);

    uint cos_idx = cos_sin_idx;
    uint sin_idx = cos_sin_idx;
#else
    uint cos_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_h, 0, 0);
    uint sin_idx = INPUT2_GET_INDEX(cos_sin_b, cos_sin_h, 0, 0);
#endif
#else
#   error "rope_opt.cl - 2, 3 or 4 of INPUT1_DIMS/INPUT2_DIMS is supported only"
#endif

    uint output_idx = OUTPUT_GET_INDEX(b, h, p, 0);

#ifdef FUSE_RMS_NORM
#ifdef INPUT_INTERLEAVED
#   error "rope_opt.cl - FUSE_RMS_NORM does not support INPUT_INTERLEAVED"
#endif
#if INPUT0_IS_BF16 || OUTPUT_IS_BF16 || INPUT3_IS_BF16
#   error "rope_opt.cl - FUSE_RMS_NORM does not support bf16"
#endif
#if VEC_SIZE == 1
#   error "rope_opt.cl - FUSE_RMS_NORM requires VEC_SIZE > 1"
#endif
#ifndef RMS_SUB_GROUP_SIZE
    __local float rms_partial[RMS_WORKERS];
#endif
#endif

#if VEC_SIZE == 1
#ifdef INPUT_INTERLEAVED
    ACCUMULATOR_TYPE in1 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + 2 * r]);
    ACCUMULATOR_TYPE in2 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + 2 * r + 1]);
#else
    ACCUMULATOR_TYPE in1 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r]);
    ACCUMULATOR_TYPE in2 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + HALF_ROTARY_NDIMS + r]);
#endif

    ACCUMULATOR_TYPE cosv = DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + r]);
    ACCUMULATOR_TYPE sinv = DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + r]);
    ACCUMULATOR_TYPE res = cosv * in1 - sinv * in2;
    output[output_idx + r] = TO_OUTPUT_TYPE(res);

    cosv = DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + COS_SIN_TABLE_OFFSET + r]);
    sinv = DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + COS_SIN_TABLE_OFFSET + r]);
    res = cosv * in2 + sinv * in1;
    output[output_idx + HALF_ROTARY_NDIMS + r] = TO_OUTPUT_TYPE(res);
#else
#ifdef INPUT_INTERLEAVED
    const uint packed_offset = input_idx + 2 * r;
    INPUT_VEC_TYPE packed1;
    INPUT_VEC_TYPE packed2;
    if (packed_offset % VEC_SIZE == 0) {
        packed1 = *(INPUT_VEC_TYPE*)(input + packed_offset);
        packed2 = *(INPUT_VEC_TYPE*)(input + packed_offset + VEC_SIZE);
    } else {
        packed1 = CAT(vload, VEC_SIZE)(0, input + packed_offset);
        packed2 = CAT(vload, VEC_SIZE)(0, input + packed_offset + VEC_SIZE);
    }
    #if INPUT0_IS_BF16
    MAKE_VECTOR_TYPE(float, VEC_SIZE) din1;
    MAKE_VECTOR_TYPE(float, VEC_SIZE) din2;
    UNPACK_BF1616_VEC_1(din1, packed1, packed2);
    UNPACK_BF1616_VEC_2(din2, packed1, packed2);
    #elif VEC_SIZE == 16
    INPUT_VEC_TYPE in1;
    INPUT_VEC_TYPE in2;
    UNPACK_HALF16_VEC_1(in1, packed1, packed2);
    UNPACK_HALF16_VEC_2(in2, packed1, packed2);
    #elif VEC_SIZE == 8
    INPUT_VEC_TYPE in1;
    INPUT_VEC_TYPE in2;
    UNPACK_FLOAT_VEC_1(in1, packed1, packed2);
    UNPACK_FLOAT_VEC_2(in2, packed1, packed2);
    #endif
#else
#if (HEAD_SIZE % VEC_SIZE) == 0
    INPUT_VEC_TYPE in1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE in2 = *(INPUT_VEC_TYPE*)(input + input_idx + HALF_ROTARY_NDIMS + r);
#else
    INPUT_VEC_TYPE in1 = CAT(vload, VEC_SIZE)(0, input + input_idx + r);
    INPUT_VEC_TYPE in2 = CAT(vload, VEC_SIZE)(0, input + input_idx + HALF_ROTARY_NDIMS + r);
#endif
#ifdef FUSE_RMS_NORM
    float rms_scale;
    {
        // Mirror rms_gpu_bfyx_opt.cl arithmetic so the fused path matches the standalone RMSNorm.
        float partial = 0.0f;
        unroll_for (uint i = 0; i < VEC_SIZE; ++i) {
            partial += native_powr(convert_float(in1[i]), 2);
            partial += native_powr(convert_float(in2[i]), 2);
        }
#ifdef ENABLE_IO_COPY
        const uint tail_lane = r / VEC_SIZE;
        for (uint _tc = tail_lane * VEC_SIZE; _tc + VEC_SIZE <= ROPE_TAIL_LEN; _tc += ROPE_TAIL_WORKERS * VEC_SIZE) {
            INPUT_VEC_TYPE tail_v = CAT(vload, VEC_SIZE)(0, input + input_idx + ROTARY_NDIMS + _tc);
            unroll_for (uint i = 0; i < VEC_SIZE; ++i) {
                partial += native_powr(convert_float(tail_v[i]), 2);
            }
        }
        for (uint _ti = ROPE_TAIL_LEN / VEC_SIZE * VEC_SIZE + tail_lane; _ti < ROPE_TAIL_LEN; _ti += ROPE_TAIL_WORKERS) {
            partial += native_powr(convert_float(input[input_idx + ROTARY_NDIMS + _ti]), 2);
        }
#endif
        float total = 0.0f;
#ifdef RMS_SUB_GROUP_SIZE
        // The workgroup [1, n1, n2 * RMS_WORKERS] can hold several heads along dimensions 1 and 2, and the lane of a
        // work item is its linear local id l1 + n1 * l2. Sum the partials of this head in worker order, like the
        // local-memory path, so both paths give the same result.
        const uint head_l2 = get_local_id(2) - get_local_id(2) % RMS_WORKERS;
        unroll_for (uint i = 0; i < RMS_WORKERS; ++i) {
            total += intel_sub_group_shuffle(partial, get_local_id(1) + (head_l2 + i) * get_local_size(1));
        }
#else
        rms_partial[get_local_id(2)] = partial;
        barrier(CLK_LOCAL_MEM_FENCE);

        unroll_for (uint i = 0; i < RMS_WORKERS; ++i) {
            total += rms_partial[i];
        }
#endif
        rms_scale = native_powr(sqrt(total / (float)HEAD_SIZE + RMS_EPSILON), -1);

        unroll_for (uint i = 0; i < VEC_SIZE; ++i) {
            in1[i] = (INPUT0_TYPE)(rms_scale * convert_float(in1[i]) * convert_float(gamma[r + i]));
            in2[i] = (INPUT0_TYPE)(rms_scale * convert_float(in2[i]) *
                                   convert_float(gamma[HALF_ROTARY_NDIMS + r + i]));
        }
    }
#endif
#endif
    INPUT_VEC_TYPE cos1 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r);
    INPUT_VEC_TYPE cos2 = *(INPUT_VEC_TYPE*)(cos + cos_idx + COS_SIN_TABLE_OFFSET + r);
    INPUT_VEC_TYPE sin1 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r);
    INPUT_VEC_TYPE sin2 = *(INPUT_VEC_TYPE*)(sin + sin_idx + COS_SIN_TABLE_OFFSET + r);

    #if INPUT0_IS_BF16
    #ifndef INPUT_INTERLEAVED
    MAKE_VECTOR_TYPE(float, VEC_SIZE) din1 = CONVERT_AS_BFLOAT16_FLOAT(in1, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) din2 = CONVERT_AS_BFLOAT16_FLOAT(in2, VEC_SIZE);
    #endif
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dcos1 = CONVERT_AS_BFLOAT16_FLOAT(cos1, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dcos2 = CONVERT_AS_BFLOAT16_FLOAT(cos2, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dsin1 = CONVERT_AS_BFLOAT16_FLOAT(sin1, VEC_SIZE);
    MAKE_VECTOR_TYPE(float, VEC_SIZE) dsin2 = CONVERT_AS_BFLOAT16_FLOAT(sin2, VEC_SIZE);

    MAKE_VECTOR_TYPE(float, VEC_SIZE) out1 = dcos1 * din1 - dsin1 * din2;
    MAKE_VECTOR_TYPE(float, VEC_SIZE) out2 = dcos2 * din2 + dsin2 * din1;

    #if (HEAD_SIZE % VEC_SIZE) == 0
    *(INPUT_VEC_TYPE*)(output + output_idx + r) = CONVERT_BFLOAT16_AS_USHORT(out1, VEC_SIZE);
    *(INPUT_VEC_TYPE*)(output + output_idx + HALF_ROTARY_NDIMS + r) = CONVERT_BFLOAT16_AS_USHORT(out2, VEC_SIZE);
    #else
    CAT(vstore, VEC_SIZE)(CONVERT_BFLOAT16_AS_USHORT(out1, VEC_SIZE), 0, output + output_idx + r);
    CAT(vstore, VEC_SIZE)(CONVERT_BFLOAT16_AS_USHORT(out2, VEC_SIZE), 0, output + output_idx + HALF_ROTARY_NDIMS + r);
    #endif
    #else
    OUTPUT_VEC_TYPE out1 = cos1 * in1 - sin1 * in2;
    OUTPUT_VEC_TYPE out2 = cos2 * in2 + sin2 * in1;

    #if (HEAD_SIZE % VEC_SIZE) == 0
    *(OUTPUT_VEC_TYPE*)(output + output_idx + r) = out1;
    *(OUTPUT_VEC_TYPE*)(output + output_idx + HALF_ROTARY_NDIMS + r) = out2;
    #else
    CAT(vstore, VEC_SIZE)(out1, 0, output + output_idx + r);
    CAT(vstore, VEC_SIZE)(out2, 0, output + output_idx + HALF_ROTARY_NDIMS + r);
    #endif
    #endif

#if defined(FUSE_RMS_NORM) && defined(ENABLE_IO_COPY)
    {
        // Re-read the tail (hot in L1) to avoid GRF spills on wide tails (e.g., ROPE_TAIL_LEN = 192).
        // Use whole-vector SSA conversion rather than element-wise writes into an uninitialized vector
        // inside the loop (which triggers an off-by-one iteration miscompilation in IGC 2.10.8).
        const uint tail_lane = r / VEC_SIZE;
        for (uint _tc = tail_lane * VEC_SIZE; _tc + VEC_SIZE <= ROPE_TAIL_LEN; _tc += ROPE_TAIL_WORKERS * VEC_SIZE) {
            MAKE_VECTOR_TYPE(float, VEC_SIZE) tail_in =
                CAT(convert_float, VEC_SIZE)(CAT(vload, VEC_SIZE)(0, input + input_idx + ROTARY_NDIMS + _tc));
            MAKE_VECTOR_TYPE(float, VEC_SIZE) tail_gamma =
                CAT(convert_float, VEC_SIZE)(CAT(vload, VEC_SIZE)(0, gamma + ROTARY_NDIMS + _tc));
            OUTPUT_VEC_TYPE tail_out = CAT(CAT(convert_, OUTPUT_TYPE), VEC_SIZE)(rms_scale * tail_in * tail_gamma);
            CAT(vstore, VEC_SIZE)(tail_out, 0, output + output_idx + ROTARY_NDIMS + _tc);
        }
        for (uint _ti = ROPE_TAIL_LEN / VEC_SIZE * VEC_SIZE + tail_lane; _ti < ROPE_TAIL_LEN; _ti += ROPE_TAIL_WORKERS) {
            output[output_idx + ROTARY_NDIMS + _ti] =
                TO_OUTPUT_TYPE(rms_scale * convert_float(input[input_idx + ROTARY_NDIMS + _ti]) *
                               convert_float(gamma[ROTARY_NDIMS + _ti]));
        }
    }
#endif
#endif

#ifndef FUSE_RMS_NORM
    ROPE_COPY_TAIL(r / VEC_SIZE, input_idx, output_idx)
#endif
}
#endif

#ifdef RotateInterleaved
KERNEL(rope_opt)(
    OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* cos,
    const __global INPUT2_TYPE* sin,
    __global OUTPUT_TYPE* output) {
#if VEC_SIZE != 1 && VEC_SIZE != 8 && VEC_SIZE != 16
#   error "rope_opt.cl - VEC_SIZE must be one of {1, 8, 16}"
#endif
    const uint b = get_global_id(0);
    const uint h = get_global_id(1);
    const uint p = ((uint)get_global_id(2) * VEC_SIZE) / HALF_ROTARY_NDIMS;
    const uint r = 2 * (((uint)get_global_id(2) * VEC_SIZE) % HALF_ROTARY_NDIMS);

#ifdef ENABLE_TRANSPOSE
    uint input_idx = INPUT0_GET_INDEX(b, p, h, 0);
#else
    uint input_idx = INPUT0_GET_INDEX(b, h, p, 0);
#endif

    uint cos_sin_b = b < INPUT1_BATCH_NUM ? b : 0;
    uint cos_sin_h = h < INPUT1_FEATURE_NUM ? h : 0;
    uint cos_sin_p = p < INPUT1_SIZE_Y ? p : 0;

#ifndef SIN_COS_HAVE_DYNAMIC_PADDINGS
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_h, cos_sin_p, 0);

    uint cos_idx = cos_sin_idx;
    uint sin_idx = cos_sin_idx;
#else
    uint cos_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_h, cos_sin_p, 0);
    uint sin_idx = INPUT2_GET_INDEX(cos_sin_b, cos_sin_h, cos_sin_p, 0);
#endif

    uint output_idx = OUTPUT_GET_INDEX(b, h, p, 0);

#if VEC_SIZE == 1
    float in1 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r]);
    float in2 = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r + 1]);

    output[output_idx + r] = TO_OUTPUT_TYPE(DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + r]) * in1 - DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + r]) * in2);
    output[output_idx + r + 1] = TO_OUTPUT_TYPE(DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + r + 1]) * in2 + DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + r + 1]) * in1);
#elif VEC_SIZE == 8
    INPUT_VEC_TYPE inv1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE inv2 = *(INPUT_VEC_TYPE*)(input + input_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE cosv1 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r);
    INPUT_VEC_TYPE sinv1 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r);
    INPUT_VEC_TYPE cosv2 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE sinv2 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r + VEC_SIZE);

    float8 in1, in2, cos1, sin1, cos2, sin2;
    UNPACK_FLOAT_VEC_1(in1, inv1, inv2);
    UNPACK_FLOAT_VEC_2(in2, inv1, inv2);
    UNPACK_FLOAT_VEC_1(cos1, cosv1, cosv2);
    UNPACK_FLOAT_VEC_2(cos2, cosv1, cosv2);
    UNPACK_FLOAT_VEC_1(sin1, sinv1, sinv2);
    UNPACK_FLOAT_VEC_2(sin2, sinv1, sinv2);

    float8 out1 = cos1 * in1 - sin1 * in2;
    float8 out2 = sin2 * in1 + cos2 * in2;

    *(float8*)(output + output_idx + r) =
        (float8)(out1.s0, out2.s0, out1.s1, out2.s1, out1.s2, out2.s2, out1.s3, out2.s3);
    *(float8*)(output + output_idx + r + VEC_SIZE) =
        (float8)(out1.s4, out2.s4, out1.s5, out2.s5, out1.s6, out2.s6, out1.s7, out2.s7);
#elif VEC_SIZE == 16
    INPUT_VEC_TYPE inv1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE inv2 = *(INPUT_VEC_TYPE*)(input + input_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE cosv1 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r);
    INPUT_VEC_TYPE sinv1 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r);
    INPUT_VEC_TYPE cosv2 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE sinv2 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r + VEC_SIZE);

    #if INPUT0_IS_BF16
    float16 in1, in2, cos1, sin1, cos2, sin2;
    UNPACK_BF1616_VEC_1(in1, inv1, inv2);
    UNPACK_BF1616_VEC_2(in2, inv1, inv2);
    UNPACK_BF1616_VEC_1(cos1, cosv1, cosv2);
    UNPACK_BF1616_VEC_2(cos2, cosv1, cosv2);
    UNPACK_BF1616_VEC_1(sin1, sinv1, sinv2);
    UNPACK_BF1616_VEC_2(sin2, sinv1, sinv2);

    float16 out1 = cos1 * in1 - sin1 * in2;
    float16 out2 = sin2 * in1 + cos2 * in2;

    INPUT_VEC_TYPE outputv1, outputv2;
    PACK_BF1616_VEC_1(outputv1, out1, out2);
    PACK_BF1616_VEC_2(outputv2, out1, out2);

    *(INPUT_VEC_TYPE*)(output + output_idx + r) = outputv1;
    *(INPUT_VEC_TYPE*)(output + output_idx + r + VEC_SIZE) = outputv2;
    #else
    INPUT_VEC_TYPE in1, in2, cos1, sin1, cos2, sin2;
    UNPACK_HALF16_VEC_1(in1, inv1, inv2);
    UNPACK_HALF16_VEC_2(in2, inv1, inv2);
    UNPACK_HALF16_VEC_1(cos1, cosv1, cosv2);
    UNPACK_HALF16_VEC_2(cos2, cosv1, cosv2);
    UNPACK_HALF16_VEC_1(sin1, sinv1, sinv2);
    UNPACK_HALF16_VEC_2(sin2, sinv1, sinv2);

    half16 out1 = cos1 * in1 - sin1 * in2;
    half16 out2 = sin2 * in1 + cos2 * in2;

    half16 outputv1, outputv2;
    PACK_HALF16_VEC_1(outputv1, out1, out2);
    PACK_HALF16_VEC_2(outputv2, out1, out2);

    *(half16*)(output + output_idx + r) = outputv1;
    *(half16*)(output + output_idx + r + VEC_SIZE) = outputv2;
    #endif
#endif

    ROPE_COPY_TAIL(r / (2 * VEC_SIZE), input_idx, output_idx)
}
#endif

#ifdef LTX_VIDEO
KERNEL(rope_opt)(
    OPTIONAL_SHAPE_INFO_ARG const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* cos,
    const __global INPUT2_TYPE* sin,
    __global OUTPUT_TYPE* output) {
#if VEC_SIZE != 1 && VEC_SIZE != 8 && VEC_SIZE != 16
#   error "rope_opt.cl - VEC_SIZE must be one of {1, 8, 16}"
#endif

    const uint b = get_global_id(0);
    const uint p = get_global_id(1);
    const uint r = 2 * (((uint)get_global_id(2) * VEC_SIZE) % HALF_ROTARY_NDIMS);

    // Input layout: [batch, seq_len, 2048]
    uint input_idx = INPUT0_GET_INDEX(b, p, 0, 0);

    // Cos/Sin layout: [batch, seq_len, 2048]
    uint cos_sin_b = b < INPUT1_BATCH_NUM ? b : 0;
    uint cos_sin_p = p < INPUT1_FEATURE_NUM ? p : 0;

#ifndef SIN_COS_HAVE_DYNAMIC_PADDINGS
    uint cos_sin_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_p, 0, 0);
    uint cos_idx = cos_sin_idx;
    uint sin_idx = cos_sin_idx;
#else
    uint cos_idx = INPUT1_GET_INDEX(cos_sin_b, cos_sin_p, 0, 0);
    uint sin_idx = INPUT2_GET_INDEX(cos_sin_b, cos_sin_p, 0, 0);
#endif

    uint output_idx = OUTPUT_GET_INDEX(b, p, 0, 0);

#if VEC_SIZE == 1
    // Scalar processing: process one complex pair at a time
    float in_real = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r]);      // real part
    float in_imag = DECODE_INPUT0_COMPUTE_TYPE(input[input_idx + r + 1]);  // imaginary part

    float cos_val = DECODE_INPUT1_COMPUTE_TYPE(cos[cos_idx + r]);
    float sin_val = DECODE_INPUT2_COMPUTE_TYPE(sin[sin_idx + r]);

    // Complex rotation: (real + i*imag) * (cos + i*sin)
    // out_real = real * cos - imag * sin
    // out_imag = real * sin + imag * cos
    output[output_idx + r] = TO_OUTPUT_TYPE(cos_val * in_real - sin_val * in_imag);
    output[output_idx + r + 1] = TO_OUTPUT_TYPE(sin_val * in_real + cos_val * in_imag);

#elif VEC_SIZE == 8
    // Vector processing: 8 complex pairs (16 elements) at a time
    INPUT_VEC_TYPE inv1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE inv2 = *(INPUT_VEC_TYPE*)(input + input_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE cosv1 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r);
    INPUT_VEC_TYPE sinv1 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r);
    INPUT_VEC_TYPE cosv2 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE sinv2 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r + VEC_SIZE);

    float8 in_real, in_imag, cos_val, sin_val, cos_val2, sin_val2;
    UNPACK_FLOAT_VEC_1(in_real, inv1, inv2);   // Extract real parts
    UNPACK_FLOAT_VEC_2(in_imag, inv1, inv2);   // Extract imaginary parts
    UNPACK_FLOAT_VEC_1(cos_val, cosv1, cosv2);
    UNPACK_FLOAT_VEC_2(cos_val2, cosv1, cosv2);
    UNPACK_FLOAT_VEC_1(sin_val, sinv1, sinv2);
    UNPACK_FLOAT_VEC_2(sin_val2, sinv1, sinv2);

    float8 out_real = cos_val * in_real - sin_val * in_imag;
    float8 out_imag = sin_val2 * in_real + cos_val2 * in_imag;

    // Interleave back: [real0, imag0, real1, imag1, ...]
    *(float8*)(output + output_idx + r) =
        (float8)(out_real.s0, out_imag.s0, out_real.s1, out_imag.s1, 
                 out_real.s2, out_imag.s2, out_real.s3, out_imag.s3);
    *(float8*)(output + output_idx + r + VEC_SIZE) =
        (float8)(out_real.s4, out_imag.s4, out_real.s5, out_imag.s5, 
                 out_real.s6, out_imag.s6, out_real.s7, out_imag.s7);

#elif VEC_SIZE == 16
    // Half precision vector processing: 16 complex pairs (32 elements) at a time
    INPUT_VEC_TYPE inv1 = *(INPUT_VEC_TYPE*)(input + input_idx + r);
    INPUT_VEC_TYPE inv2 = *(INPUT_VEC_TYPE*)(input + input_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE cosv1 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r);
    INPUT_VEC_TYPE sinv1 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r);
    INPUT_VEC_TYPE cosv2 = *(INPUT_VEC_TYPE*)(cos + cos_idx + r + VEC_SIZE);
    INPUT_VEC_TYPE sinv2 = *(INPUT_VEC_TYPE*)(sin + sin_idx + r + VEC_SIZE);

    #if INPUT0_IS_BF16
    float16 in_real, in_imag, cos_val, sin_val, cos_val2, sin_val2;
    UNPACK_BF1616_VEC_1(in_real, inv1, inv2);
    UNPACK_BF1616_VEC_2(in_imag, inv1, inv2);
    UNPACK_BF1616_VEC_1(cos_val, cosv1, cosv2);
    UNPACK_BF1616_VEC_2(cos_val2, cosv1, cosv2);
    UNPACK_BF1616_VEC_1(sin_val, sinv1, sinv2);
    UNPACK_BF1616_VEC_2(sin_val2, sinv1, sinv2);

    float16 out_real = cos_val * in_real - sin_val * in_imag;
    float16 out_imag = sin_val2 * in_real + cos_val2 * in_imag;

    INPUT_VEC_TYPE outputv1, outputv2;
    PACK_BF1616_VEC_1(outputv1, out_real, out_imag);
    PACK_BF1616_VEC_2(outputv2, out_real, out_imag);

    *(INPUT_VEC_TYPE*)(output + output_idx + r) = outputv1;
    *(INPUT_VEC_TYPE*)(output + output_idx + r + VEC_SIZE) = outputv2;
    #else
    INPUT_VEC_TYPE in_real, in_imag, cos_val, sin_val, cos_val2, sin_val2;
    UNPACK_HALF16_VEC_1(in_real, inv1, inv2);
    UNPACK_HALF16_VEC_2(in_imag, inv1, inv2);
    UNPACK_HALF16_VEC_1(cos_val, cosv1, cosv2);
    UNPACK_HALF16_VEC_2(cos_val2, cosv1, cosv2);
    UNPACK_HALF16_VEC_1(sin_val, sinv1, sinv2);
    UNPACK_HALF16_VEC_2(sin_val2, sinv1, sinv2);

    half16 out_real = cos_val * in_real - sin_val * in_imag;
    half16 out_imag = sin_val2 * in_real + cos_val2 * in_imag;

    half16 outputv1, outputv2;
    PACK_HALF16_VEC_1(outputv1, out_real, out_imag);
    PACK_HALF16_VEC_2(outputv2, out_real, out_imag);

    *(half16*)(output + output_idx + r) = outputv1;
    *(half16*)(output + output_idx + r + VEC_SIZE) = outputv2;
    #endif
#endif
}
#endif
