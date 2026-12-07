// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

float FUNC(fast_erf)(float x) {
    // If x is very big just straight up assume the result is +-1.0f
    if(x > 4.0f) return 1.0f;
    if(x < -4.0f) return -1.0f;

    float z = fabs(x);
    // Use Taylor expansion when x is close to 0
    if(z < 0.44593f) { // Cutoff where Taylor expansion is more precise than A&S formula
        // Taylor expansion with 5 terms
        const float a1 = 1.1283791670955126f;
        const float x2 = x * x;
        const float x3 = x2 * x;
        const float x5 = x3 * x2;
        const float x7 = x5 * x2;
        const float x9 = x7 * x2;

        return a1 * (x - (x3 / 3.0f) + (x5 / 10.0f) - (x7 / 42.0f) + (x9 / 216.0f));
    }
    // A&S formula has a high relative error when x is close to 0
    else {
        // From A&S Handbook of Mathematical Functions with Formulas, Graphs, and Mathematical Tables
        // Formula section 7.1.26

        const float a1 = 0.254829592f;
        const float a2 = -0.284496736f;
        const float a3 = 1.421413741f;
        const float a4 = -1.453152027f;
        const float a5 = 1.061405429f;
        const float p = 0.3275911f;

        int sign = (x >= 0) ? 1 : -1;

        float t = 1.0f / (1.0f + p * z);
        float y = 1.0f - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * native_exp(-(z * z));

        return y * sign; // A&S formula is only good for when x >= 0, however -erf(x) = erf(-x)
    }
}

inline OUTPUT_TYPE FUNC(eval_swiglu_elem)(INPUT0_TYPE gate_raw, INPUT0_TYPE up_raw) {
    ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(gate_raw);
    ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(up_raw);
#ifdef SCALE_FACTOR
    // Restore original scale before clamp / swish / up_add_val so that
    // clamp bounds and UP_ADD_VAL stay in the original (unscaled) range.
    const ACCUMULATOR_TYPE scale_factor = SCALE_FACTOR;
    gate *= scale_factor;
    value *= scale_factor;
#endif
#if GLU_TYPE == 0   // Swish
#if defined(CLAMP_MAX) && defined(CLAMP_MIN)
    gate = ACCUMULATOR_MIN_FUNC(TO_OUTPUT_COMPUTE_TYPE(CLAMP_MAX), gate);
    value = ACCUMULATOR_MIN_FUNC(ACCUMULATOR_MAX_FUNC(TO_OUTPUT_COMPUTE_TYPE(CLAMP_MIN), value), TO_OUTPUT_COMPUTE_TYPE(CLAMP_MAX));
#endif
    gate /= (ACCUMULATOR_VAL_ONE + native_exp(-SWISH_BETA * gate));
#elif GLU_TYPE == 1 // Gelu
    gate = (GEGLU_HALF * gate * (ACCUMULATOR_VAL_ONE + (FUNC_CALL(fast_erf)(gate * GEGLU_MULT))));
#elif GLU_TYPE == 2 // Gelu_Tanh
    gate = (GEGLU_HALF * gate * (ACCUMULATOR_VAL_ONE + (tanh(GEGLU_SQUARE_2_OVER_PI * gate * (ACCUMULATOR_VAL_ONE + GEGLU_MULT * gate * gate)))));
#endif
    value = (value + UP_ADD_VAL) * gate;
#ifdef SCALE_FACTOR
    value /= scale_factor;
#endif
    return TO_OUTPUT_TYPE(value);
}

#ifndef SWIGLU_VEC_SIZE
#define SWIGLU_VEC_SIZE 1
#define SWIGLU_LOCAL_VEC_DEF 1
#endif

#if SWIGLU_VEC_SIZE == 8
#define SWIGLU_IN_VEC      MAKE_VECTOR_TYPE(INPUT0_TYPE, 8)
#define SWIGLU_IN_PAIR_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, 16)
#define SWIGLU_OUT_VEC     MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8)
#define SWIGLU_VLOAD       vload8
#define SWIGLU_VLOAD_PAIR  vload16
#define SWIGLU_VSTORE      vstore8
#elif SWIGLU_VEC_SIZE == 4
#define SWIGLU_IN_VEC      MAKE_VECTOR_TYPE(INPUT0_TYPE, 4)
#define SWIGLU_IN_PAIR_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, 8)
#define SWIGLU_OUT_VEC     MAKE_VECTOR_TYPE(OUTPUT_TYPE, 4)
#define SWIGLU_VLOAD       vload4
#define SWIGLU_VLOAD_PAIR  vload8
#define SWIGLU_VSTORE      vstore4
#elif SWIGLU_VEC_SIZE == 2
#define SWIGLU_IN_VEC      MAKE_VECTOR_TYPE(INPUT0_TYPE, 2)
#define SWIGLU_IN_PAIR_VEC MAKE_VECTOR_TYPE(INPUT0_TYPE, 4)
#define SWIGLU_OUT_VEC     MAKE_VECTOR_TYPE(OUTPUT_TYPE, 2)
#define SWIGLU_VLOAD       vload2
#define SWIGLU_VLOAD_PAIR  vload4
#define SWIGLU_VSTORE      vstore2
#endif

#ifndef SWIGLU_FAST_FP_VEC
#define SWIGLU_FAST_FP_VEC 0
#endif

#if SWIGLU_VEC_SIZE > 1
#define SWIGLU_ACC_VEC     MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, SWIGLU_VEC_SIZE)
#define SWIGLU_F32_VEC     MAKE_VECTOR_TYPE(float, SWIGLU_VEC_SIZE)
#define SWIGLU_TO_ACC_VEC  CAT(convert_, SWIGLU_ACC_VEC)
#define SWIGLU_TO_F32_VEC  CAT(convert_, SWIGLU_F32_VEC)
#define SWIGLU_TO_OUT_VEC  CAT(convert_, SWIGLU_OUT_VEC)
#endif

#if SWIGLU_VEC_SIZE > 1 && GLU_TYPE == 0 && SWIGLU_FAST_FP_VEC
inline SWIGLU_OUT_VEC FUNC(eval_swiglu_vec)(SWIGLU_IN_VEC gate_raw, SWIGLU_IN_VEC up_raw) {
    SWIGLU_ACC_VEC gate = SWIGLU_TO_ACC_VEC(gate_raw);
    SWIGLU_ACC_VEC value = SWIGLU_TO_ACC_VEC(up_raw);
#ifdef SCALE_FACTOR
    const SWIGLU_ACC_VEC scale_factor = (SWIGLU_ACC_VEC)(TO_ACCUMULATOR_TYPE(SCALE_FACTOR));
    gate *= scale_factor;
    value *= scale_factor;
#endif
#if defined(CLAMP_MAX) && defined(CLAMP_MIN)
    gate = fmin((SWIGLU_ACC_VEC)(TO_ACCUMULATOR_TYPE(CLAMP_MAX)), gate);
    value = fmin(fmax((SWIGLU_ACC_VEC)(TO_ACCUMULATOR_TYPE(CLAMP_MIN)), value), (SWIGLU_ACC_VEC)(TO_ACCUMULATOR_TYPE(CLAMP_MAX)));
#endif
    SWIGLU_F32_VEC gate_f = SWIGLU_TO_F32_VEC(gate);
    gate = SWIGLU_TO_ACC_VEC(gate_f / ((SWIGLU_F32_VEC)(1.0f) + native_exp((SWIGLU_F32_VEC)(-SWISH_BETA) * gate_f)));
    value = (value + (SWIGLU_ACC_VEC)(TO_ACCUMULATOR_TYPE(UP_ADD_VAL))) * gate;
#ifdef SCALE_FACTOR
    value /= scale_factor;
#endif
    return SWIGLU_TO_OUT_VEC(value);
}
#endif

#if !IS_DYNAMIC
__attribute__((reqd_work_group_size(LWS0, LWS1, LWS2)))
#endif
KERNEL(swiglu_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output)
{
#if OUTPUT_DIMS == 5
    const ulong total_elems = (ulong)OUTPUT_BATCH_NUM * (ulong)OUTPUT_FEATURE_NUM *
                              (ulong)OUTPUT_SIZE_Z * (ulong)OUTPUT_SIZE_Y * (ulong)OUTPUT_SIZE_X;
#else
    const ulong total_elems = (ulong)OUTPUT_BATCH_NUM * (ulong)OUTPUT_FEATURE_NUM *
                              (ulong)OUTPUT_SIZE_Y * (ulong)OUTPUT_SIZE_X;
#endif

#if SWIGLU_VEC_SIZE > 1
    const ulong x_base = (ulong)get_global_id(0) * (ulong)SWIGLU_VEC_SIZE;
    if (x_base >= total_elems) {
        return;
    }

#if GLU_STRIDE == 2 || ((GLU_STRIDE % SWIGLU_VEC_SIZE) == 0)
    if (x_base + (ulong)SWIGLU_VEC_SIZE <= total_elems) {
#if GLU_STRIDE == 2
        const SWIGLU_IN_PAIR_VEC pair_vec = SWIGLU_VLOAD_PAIR(0, input + (x_base << 1));
#if GATE_IDX == 0
        const SWIGLU_IN_VEC gate_vec = pair_vec.even;
        const SWIGLU_IN_VEC up_vec   = pair_vec.odd;
#else
        const SWIGLU_IN_VEC up_vec   = pair_vec.even;
        const SWIGLU_IN_VEC gate_vec = pair_vec.odd;
#endif
#else
        const ulong y_base = x_base + (x_base / (ulong)GLU_STRIDE) * (ulong)GLU_STRIDE;
        const SWIGLU_IN_VEC in0_vec = SWIGLU_VLOAD(0, input + y_base);
        const SWIGLU_IN_VEC in1_vec = SWIGLU_VLOAD(0, input + y_base + (ulong)GLU_STRIDE);
#if GATE_IDX == 0
        const SWIGLU_IN_VEC gate_vec = in0_vec;
        const SWIGLU_IN_VEC up_vec   = in1_vec;
#else
        const SWIGLU_IN_VEC up_vec   = in0_vec;
        const SWIGLU_IN_VEC gate_vec = in1_vec;
#endif
#endif
#if GLU_TYPE == 0 && SWIGLU_FAST_FP_VEC
        SWIGLU_OUT_VEC out_vec = FUNC_CALL(eval_swiglu_vec)(gate_vec, up_vec);
#else
        SWIGLU_OUT_VEC out_vec;
        out_vec.s0 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s0, up_vec.s0);
        out_vec.s1 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s1, up_vec.s1);
#if SWIGLU_VEC_SIZE >= 4
        out_vec.s2 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s2, up_vec.s2);
        out_vec.s3 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s3, up_vec.s3);
#endif
#if SWIGLU_VEC_SIZE == 8
        out_vec.s4 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s4, up_vec.s4);
        out_vec.s5 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s5, up_vec.s5);
        out_vec.s6 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s6, up_vec.s6);
        out_vec.s7 = FUNC_CALL(eval_swiglu_elem)(gate_vec.s7, up_vec.s7);
#endif
#endif
        SWIGLU_VSTORE(out_vec, 0, output + x_base);
        return;
    }
#endif

    for (uint k = 0u; k < (uint)SWIGLU_VEC_SIZE; ++k) {
        const ulong x = x_base + (ulong)k;
        if (x >= total_elems) {
            break;
        }
#if GLU_STRIDE == 2
        const ulong y = x << 1;
#if GATE_IDX == 0
        output[x] = FUNC_CALL(eval_swiglu_elem)(input[y], input[y + 1ul]);
#else
        output[x] = FUNC_CALL(eval_swiglu_elem)(input[y + 1ul], input[y]);
#endif
#else
        const ulong y = x + (x / (ulong)GLU_STRIDE) * (ulong)GLU_STRIDE;
#if GATE_IDX == 0
        output[x] = FUNC_CALL(eval_swiglu_elem)(input[y], input[y + (ulong)GLU_STRIDE]);
#else
        output[x] = FUNC_CALL(eval_swiglu_elem)(input[y + (ulong)GLU_STRIDE], input[y]);
#endif
#endif
    }
#else
    const ulong x = (ulong)get_global_linear_id();
    if (x >= total_elems) {
        return;
    }
#if GLU_STRIDE == 2
    const ulong y = x << 1;
#if GATE_IDX == 0
    output[x] = FUNC_CALL(eval_swiglu_elem)(input[y], input[y + 1ul]);
#else
    output[x] = FUNC_CALL(eval_swiglu_elem)(input[y + 1ul], input[y]);
#endif
#else
    const ulong y = x + (x / (ulong)GLU_STRIDE) * (ulong)GLU_STRIDE;
#if GATE_IDX == 0
    output[x] = FUNC_CALL(eval_swiglu_elem)(input[y], input[y + (ulong)GLU_STRIDE]);
#else
    output[x] = FUNC_CALL(eval_swiglu_elem)(input[y + (ulong)GLU_STRIDE], input[y]);
#endif
#endif
#endif
}

#ifdef SWIGLU_IN_VEC
#undef SWIGLU_IN_VEC
#undef SWIGLU_IN_PAIR_VEC
#undef SWIGLU_OUT_VEC
#undef SWIGLU_VLOAD
#undef SWIGLU_VLOAD_PAIR
#undef SWIGLU_VSTORE
#endif
#ifdef SWIGLU_LOCAL_VEC_DEF
#undef SWIGLU_LOCAL_VEC_DEF
#undef SWIGLU_VEC_SIZE
#endif
