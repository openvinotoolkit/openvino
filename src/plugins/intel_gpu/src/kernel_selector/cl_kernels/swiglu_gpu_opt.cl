// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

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

#if !IS_DYNAMIC
__attribute__((reqd_work_group_size(LWS0, LWS1, LWS2)))
#endif
KERNEL(swiglu_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
)
{
#if VEC_SIZE == 8
    typedef MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) acc_vec_t;
    typedef MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out_vec_t;

    const size_t out_idx = get_global_linear_id() * (size_t)VEC_SIZE;
#if GLU_STRIDE == 2
    const size_t in_base = (size_t)2 * out_idx;
    const acc_vec_t in_lo = TO_ACCUMULATOR_VECTOR_TYPE(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload8(0, input + in_base), 8), 8);
    const acc_vec_t in_hi = TO_ACCUMULATOR_VECTOR_TYPE(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload8(1, input + in_base), 8), 8);
    const acc_vec_t in_even = (acc_vec_t)(in_lo.s0, in_lo.s2, in_lo.s4, in_lo.s6, in_hi.s0, in_hi.s2, in_hi.s4, in_hi.s6);
    const acc_vec_t in_odd  = (acc_vec_t)(in_lo.s1, in_lo.s3, in_lo.s5, in_lo.s7, in_hi.s1, in_hi.s3, in_hi.s5, in_hi.s7);
    #if GATE_IDX == 0
    acc_vec_t gate = in_even;
    acc_vec_t value = in_odd;
    #else
    acc_vec_t value = in_even;
    acc_vec_t gate = in_odd;
    #endif
#else
    const size_t in_base = out_idx + ((out_idx / (size_t)GLU_STRIDE) * (size_t)GLU_STRIDE);

    #if GATE_IDX == 0
    acc_vec_t gate = TO_ACCUMULATOR_VECTOR_TYPE(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload8(0, input + in_base), 8), 8);
    acc_vec_t value = TO_ACCUMULATOR_VECTOR_TYPE(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload8(0, input + in_base + (size_t)GLU_STRIDE), 8), 8);
    #else
    acc_vec_t value = TO_ACCUMULATOR_VECTOR_TYPE(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload8(0, input + in_base), 8), 8);
    acc_vec_t gate = TO_ACCUMULATOR_VECTOR_TYPE(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload8(0, input + in_base + (size_t)GLU_STRIDE), 8), 8);
    #endif
#endif
#ifdef SCALE_FACTOR
    const acc_vec_t scale_factor = (acc_vec_t)(SCALE_FACTOR);
    gate *= scale_factor;
    value *= scale_factor;
#endif
#if GLU_TYPE == 0   // Swish
    #if defined(CLAMP_MAX) && defined(CLAMP_MIN)
    gate = ACCUMULATOR_MIN_FUNC((acc_vec_t)(CLAMP_MAX), gate);
    value = ACCUMULATOR_MIN_FUNC(ACCUMULATOR_MAX_FUNC((acc_vec_t)(CLAMP_MIN), value), (acc_vec_t)(CLAMP_MAX));
    #endif
    gate /= ((acc_vec_t)(ACCUMULATOR_VAL_ONE) + native_exp(-(acc_vec_t)(SWISH_BETA) * gate));
#elif GLU_TYPE == 1 // Gelu
    unroll_for (uint v = 0; v < VEC_SIZE; ++v) {
        gate[v] = GEGLU_HALF * gate[v] * (ACCUMULATOR_VAL_ONE + FUNC_CALL(fast_erf)(gate[v] * GEGLU_MULT));
    }
#elif GLU_TYPE == 2 // Gelu_Tanh
    gate = (acc_vec_t)(GEGLU_HALF) * gate * ((acc_vec_t)(ACCUMULATOR_VAL_ONE) +
           tanh((acc_vec_t)(GEGLU_SQUARE_2_OVER_PI) * gate * ((acc_vec_t)(ACCUMULATOR_VAL_ONE) + (acc_vec_t)(GEGLU_MULT) * gate * gate)));
#endif
    value = (value + (acc_vec_t)(UP_ADD_VAL)) * gate;
#ifdef SCALE_FACTOR
    value /= scale_factor;
#endif

#if HAS_FUSED_OPS
    const uint elem_spatial = (uint)get_global_id(GWS_YX) * (uint)VEC_SIZE;
    const uint f = (uint)get_global_id(GWS_FEATURE);
    const uint b = (uint)get_global_id(GWS_BATCH);
    const uint out_size_x = (uint)OUTPUT_SIZE_X;
    #if OUTPUT_DIMS == 5
    const uint out_size_y = (uint)OUTPUT_SIZE_Y;
    #endif
    out_vec_t out_vec;
    unroll_for (uint v = 0; v < VEC_SIZE; ++v) {
        const uint cur_spatial = elem_spatial + v;
        const uint cur_x = cur_spatial % out_size_x;
        #if OUTPUT_DIMS == 5
        const uint cur_yz = cur_spatial / out_size_x;
        const uint cur_y = cur_yz % out_size_y;
        const uint cur_z = cur_yz / out_size_y;
        #else
        const uint cur_y = cur_spatial / out_size_x;
        #endif
        ACCUMULATOR_TYPE elem_res = value[v];
        FUSED_OPS;
        out_vec[v] = FUSED_OPS_RESULT;
    }
    vstore8(out_vec, 0, output + out_idx);
#else
    vstore8(TO_OUTPUT_VECTOR_TYPE(value, 8), 0, output + out_idx);
#endif
#else // VEC_SIZE == 1
    const size_t x = get_global_linear_id();
#if GLU_STRIDE == 2 // alternating
    const size_t y = (size_t)GLU_STRIDE * x;
#else // split
    const size_t y = x + ((x / (size_t)GLU_STRIDE) * (size_t)GLU_STRIDE);
#endif

#if GATE_IDX == 0
    ACCUMULATOR_TYPE gate = TO_ACCUMULATOR_TYPE(DECODE_INPUT0_COMPUTE_TYPE(input[y]));
    #if GLU_STRIDE == 2
        ACCUMULATOR_TYPE value = TO_ACCUMULATOR_TYPE(DECODE_INPUT0_COMPUTE_TYPE(input[y + 1]));
    #else
        ACCUMULATOR_TYPE value = TO_ACCUMULATOR_TYPE(DECODE_INPUT0_COMPUTE_TYPE(input[y + (size_t)GLU_STRIDE]));
    #endif
#else
    #if GLU_STRIDE == 2
        // alternating mode: pair is at positions y, y+1 — gate is the odd neighbor
        ACCUMULATOR_TYPE gate = TO_ACCUMULATOR_TYPE(DECODE_INPUT0_COMPUTE_TYPE(input[y + 1]));
    #else
        ACCUMULATOR_TYPE gate = TO_ACCUMULATOR_TYPE(DECODE_INPUT0_COMPUTE_TYPE(input[y + (size_t)GLU_STRIDE]));
    #endif
    ACCUMULATOR_TYPE value = TO_ACCUMULATOR_TYPE(DECODE_INPUT0_COMPUTE_TYPE(input[y]));
#endif
#ifdef SCALE_FACTOR
    // Restore original scale before clamp / swish / up_add_val so that
    // clamp bounds and UP_ADD_VAL stay in the original (unscaled) range.
    const ACCUMULATOR_TYPE scale_factor = SCALE_FACTOR;
    gate *= scale_factor;
    value *= scale_factor;
#endif
    #if GLU_TYPE == 0   // Swish
    #if defined(CLAMP_MAX) && defined(CLAMP_MIN)
    gate = ACCUMULATOR_MIN_FUNC((ACCUMULATOR_TYPE)(CLAMP_MAX), gate);
    value = ACCUMULATOR_MIN_FUNC(ACCUMULATOR_MAX_FUNC((ACCUMULATOR_TYPE)(CLAMP_MIN), value), (ACCUMULATOR_TYPE)(CLAMP_MAX));
    #endif
    gate /= (ACCUMULATOR_VAL_ONE + native_exp(-(ACCUMULATOR_TYPE)(SWISH_BETA) * gate));
    #elif GLU_TYPE == 1 // Gelu
        gate = (GEGLU_HALF * gate * (ACCUMULATOR_VAL_ONE + (FUNC_CALL(fast_erf)(gate * GEGLU_MULT))));
    #elif GLU_TYPE == 2 // Gelu_Tanh
        gate = (GEGLU_HALF * gate * (ACCUMULATOR_VAL_ONE + (tanh(GEGLU_SQUARE_2_OVER_PI * gate * (ACCUMULATOR_VAL_ONE + GEGLU_MULT * gate * gate)))));
    #endif
    ACCUMULATOR_TYPE elem_res = (value + (ACCUMULATOR_TYPE)(UP_ADD_VAL)) * gate;
#ifdef SCALE_FACTOR
    elem_res /= scale_factor;
#endif

#if HAS_FUSED_OPS
    const uint cur_spatial = (uint)get_global_id(GWS_YX);
    const uint f = (uint)get_global_id(GWS_FEATURE);
    const uint b = (uint)get_global_id(GWS_BATCH);
    const uint out_size_x = (uint)OUTPUT_SIZE_X;
    const uint cur_x = cur_spatial % out_size_x;
    #if OUTPUT_DIMS == 5
    const uint cur_yz = cur_spatial / out_size_x;
    const uint out_size_y = (uint)OUTPUT_SIZE_Y;
    const uint cur_y = cur_yz % out_size_y;
    const uint cur_z = cur_yz / out_size_y;
    #else
    const uint cur_y = cur_spatial / out_size_x;
    #endif
    FUSED_OPS;
    output[x] = FUSED_OPS_RESULT;
#else
    output[x] = TO_OUTPUT_TYPE(elem_res);
#endif
#endif // VEC_SIZE == 8
}
