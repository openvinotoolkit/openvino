// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#if HAS_DYNAMIC_QUANTIZE
#include "include/batch_headers/bf16_utils.cl"
#include "include/dynamic_quantize_utils.cl"
#endif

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

#if HAS_DYNAMIC_QUANTIZE

inline ACCUMULATOR_TYPE FUNC(apply_glu)(ACCUMULATOR_TYPE gate, ACCUMULATOR_TYPE value) {
#ifdef SCALE_FACTOR
    const ACCUMULATOR_TYPE scale_factor = SCALE_FACTOR;
    gate *= scale_factor;
    value *= scale_factor;
#endif
#if GLU_TYPE == 0   // Swish
#if defined(CLAMP_MAX) && defined(CLAMP_MIN)
    gate = ACCUMULATOR_MIN_FUNC(TO_ACCUMULATOR_TYPE(CLAMP_MAX), gate);
    value = ACCUMULATOR_MIN_FUNC(ACCUMULATOR_MAX_FUNC(TO_ACCUMULATOR_TYPE(CLAMP_MIN), value), TO_ACCUMULATOR_TYPE(CLAMP_MAX));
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
#if defined(DQ_ROUND_TO_BF16)
    value = _convert_as_bfloat16_float(_convert_bfloat16_as_ushort(value));
#endif
    return value;
}

#if DQ_BLOCK_SIZE == 1
#define SWIGLU_DQ_VLOAD(ptr) (*(ptr))
#define SWIGLU_DQ_VSTORE(val, ptr) (*(ptr) = (val))
#define SWIGLU_DQ_IN_VEC_TYPE INPUT0_TYPE
#define SWIGLU_DQ_OUT_VEC_TYPE OUTPUT_TYPE
#else
#define SWIGLU_DQ_VLOAD(ptr) CAT(vload, DQ_BLOCK_SIZE)(0, ptr)
#define SWIGLU_DQ_VSTORE(val, ptr) CAT(vstore, DQ_BLOCK_SIZE)(val, 0, ptr)
#define SWIGLU_DQ_IN_VEC_TYPE MAKE_VECTOR_TYPE(INPUT0_TYPE, DQ_BLOCK_SIZE)
#define SWIGLU_DQ_OUT_VEC_TYPE MAKE_VECTOR_TYPE(OUTPUT_TYPE, DQ_BLOCK_SIZE)
#endif

REQD_SUB_GROUP_SIZE(SUB_GROUP_SIZE)
__attribute__((reqd_work_group_size(LWS0, LWS1, LWS2)))
KERNEL(swiglu_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    __global OUTPUT1_TYPE* output_scale
#if defined(GENERATE_PRECOMPUTED_REDUCTION)
    , __global OUTPUT2_TYPE* output_precomputed_reduction
#endif
)
{
    const uint row = (uint)get_global_id(1);
    const uint group_in_row = (uint)get_global_id(0) / SUB_GROUP_SIZE;
    const uint sglid = get_sub_group_local_id();
    const uint col_lane_off = group_in_row * DQ_I8_GROUP_SIZE + sglid * DQ_ITEMS_PER_WI;

#if INPUT0_DIMS == 5
    #if AXIS == 0
        const uint in_row_base = INPUT0_GET_INDEX(0, 0, 0, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(0, 0, 0, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(group_in_row, 0, 0, 0, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(group_in_row, 0, 0, 0, 0);
        #endif
    #elif AXIS == 1
        const uint in_row_base = INPUT0_GET_INDEX(row, 0, 0, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(row, 0, 0, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(row, group_in_row, 0, 0, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(row, group_in_row, 0, 0, 0);
        #endif
    #elif AXIS == 2
        const uint f = row % OUTPUT_FEATURE_NUM;
        const uint b = row / OUTPUT_FEATURE_NUM;
        const uint in_row_base = INPUT0_GET_INDEX(b, f, 0, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(b, f, 0, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(b, f, group_in_row, 0, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(b, f, group_in_row, 0, 0);
        #endif
    #elif AXIS == 3
        const uint z = row % OUTPUT_SIZE_Z;
        const uint tmp = row / OUTPUT_SIZE_Z;
        const uint f = tmp % OUTPUT_FEATURE_NUM;
        const uint b = tmp / OUTPUT_FEATURE_NUM;
        const uint in_row_base = INPUT0_GET_INDEX(b, f, z, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(b, f, z, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(b, f, z, group_in_row, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(b, f, z, group_in_row, 0);
        #endif
    #else
        const uint y = row % OUTPUT_SIZE_Y;
        const uint tmp0 = row / OUTPUT_SIZE_Y;
        const uint z = tmp0 % OUTPUT_SIZE_Z;
        const uint tmp1 = tmp0 / OUTPUT_SIZE_Z;
        const uint f = tmp1 % OUTPUT_FEATURE_NUM;
        const uint b = tmp1 / OUTPUT_FEATURE_NUM;
        const uint in_row_base = INPUT0_GET_INDEX(b, f, z, y, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(b, f, z, y, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(b, f, z, y, group_in_row);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(b, f, z, y, group_in_row);
        #endif
    #endif
#else
    #if AXIS == 0
        const uint in_row_base = INPUT0_GET_INDEX(0, 0, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(0, 0, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(group_in_row, 0, 0, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(group_in_row, 0, 0, 0);
        #endif
    #elif AXIS == 1
        const uint in_row_base = INPUT0_GET_INDEX(row, 0, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(row, 0, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(row, group_in_row, 0, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(row, group_in_row, 0, 0);
        #endif
    #elif AXIS == 2
        const uint f = row % OUTPUT_FEATURE_NUM;
        const uint b = row / OUTPUT_FEATURE_NUM;
        const uint in_row_base = INPUT0_GET_INDEX(b, f, 0, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(b, f, 0, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(b, f, group_in_row, 0);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(b, f, group_in_row, 0);
        #endif
    #else
        const uint y = row % OUTPUT_SIZE_Y;
        const uint tmp = row / OUTPUT_SIZE_Y;
        const uint f = tmp % OUTPUT_FEATURE_NUM;
        const uint b = tmp / OUTPUT_FEATURE_NUM;
        const uint in_row_base = INPUT0_GET_INDEX(b, f, y, 0);
        const uint out_row_base = OUTPUT_GET_INDEX(b, f, y, 0);
        const uint scale_idx = OUTPUT1_GET_INDEX(b, f, y, group_in_row);
        #if defined(GENERATE_PRECOMPUTED_REDUCTION)
            const uint reduction_idx = OUTPUT2_GET_INDEX(b, f, y, group_in_row);
        #endif
    #endif
#endif

    const uint out_lane_base = out_row_base + col_lane_off;

    ACCUMULATOR_TYPE vals[DQ_ITEMS_PER_WI];
    ACCUMULATOR_TYPE block_max = (ACCUMULATOR_TYPE)DQ_I8_MIN_ABS_MAX;

#if GLU_STRIDE == 2
    const uint in_alt_lane_base = in_row_base + col_lane_off * 2;
    unroll_for (uint i = 0; i < DQ_ITEMS_PER_WI; ++i) {
        const uint y = in_alt_lane_base + 2 * i;
#if GATE_IDX == 0
        const ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(input[y]);
        const ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(input[y + 1]);
#else
        const ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(input[y + 1]);
        const ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(input[y]);
#endif
        const ACCUMULATOR_TYPE res = FUNC_CALL(apply_glu)(gate, value);
        vals[i] = res;
        block_max = fmax(block_max, fabs(res));
    }
#else
    const uint in_half0_lane_base = in_row_base + col_lane_off;
    const uint in_half1_lane_base = in_half0_lane_base + DQ_ROW_SIZE;

    unroll_for (uint blk = 0; blk < DQ_ITEMS_PER_WI; blk += DQ_BLOCK_SIZE) {
        const SWIGLU_DQ_IN_VEC_TYPE raw0 = SWIGLU_DQ_VLOAD(input + in_half0_lane_base + blk);
        const SWIGLU_DQ_IN_VEC_TYPE raw1 = SWIGLU_DQ_VLOAD(input + in_half1_lane_base + blk);
#if DQ_BLOCK_SIZE == 1
#if GATE_IDX == 0
        const ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(raw0);
        const ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(raw1);
#else
        const ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(raw1);
        const ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(raw0);
#endif
        const ACCUMULATOR_TYPE res = FUNC_CALL(apply_glu)(gate, value);
        vals[blk] = res;
        block_max = fmax(block_max, fabs(res));
#else
        unroll_for (uint j = 0; j < DQ_BLOCK_SIZE; ++j) {
#if GATE_IDX == 0
            const ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(raw0[j]);
            const ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(raw1[j]);
#else
            const ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(raw1[j]);
            const ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(raw0[j]);
#endif
            const ACCUMULATOR_TYPE res = FUNC_CALL(apply_glu)(gate, value);
            vals[blk + j] = res;
            block_max = fmax(block_max, fabs(res));
        }
#endif
    }
#endif

    const ACCUMULATOR_TYPE block_scale = DQ_I8_SCALE(ACCUMULATOR_TYPE, sub_group_reduce_max(block_max));
#if defined(GENERATE_PRECOMPUTED_REDUCTION)
    int block_reduction = 0;
#endif

    unroll_for (uint blk = 0; blk < DQ_ITEMS_PER_WI; blk += DQ_BLOCK_SIZE) {
#if DQ_BLOCK_SIZE == 1
        const OUTPUT_TYPE q = CAT(CAT(convert_, OUTPUT_TYPE), _sat_rte)(vals[blk] * block_scale);
        SWIGLU_DQ_VSTORE(q, output + out_lane_base + blk);
#if defined(GENERATE_PRECOMPUTED_REDUCTION)
        block_reduction += (int)q;
#endif
#else
        SWIGLU_DQ_OUT_VEC_TYPE q_vec;
        unroll_for (uint j = 0; j < DQ_BLOCK_SIZE; ++j) {
            const OUTPUT_TYPE q = CAT(CAT(convert_, OUTPUT_TYPE), _sat_rte)(vals[blk + j] * block_scale);
            q_vec[j] = q;
#if defined(GENERATE_PRECOMPUTED_REDUCTION)
            block_reduction += (int)q;
#endif
        }
        SWIGLU_DQ_VSTORE(q_vec, output + out_lane_base + blk);
#endif
    }

#if defined(GENERATE_PRECOMPUTED_REDUCTION)
    block_reduction = sub_group_reduce_add(block_reduction);
#endif

    if (sglid == 0) {
        output_scale[scale_idx] = DQ_COMPUTE_OUTPUT_SCALE(block_scale);
#if defined(GENERATE_PRECOMPUTED_REDUCTION)
        output_precomputed_reduction[reduction_idx] = block_reduction;
#endif
    }
}

#else  // !HAS_DYNAMIC_QUANTIZE

#if !IS_DYNAMIC
__attribute__((reqd_work_group_size(LWS0, LWS1, LWS2)))
#endif
KERNEL(swiglu_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output)
{
#if GLU_STRIDE == 2 // alternating
    const unsigned int x = (uint)get_global_linear_id();
    const unsigned int y = GLU_STRIDE * x;
#else // split
    const unsigned int x = (uint)get_global_linear_id();
    const unsigned int y = x + ((x / GLU_STRIDE) * GLU_STRIDE);
#endif

#if GATE_IDX == 0
    ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(input[y]);
    #if GLU_STRIDE == 2
        ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(input[y + 1]);
    #else
        ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(input[y + GLU_STRIDE]);
    #endif
#else
    #if GLU_STRIDE == 2
        // alternating mode: pair is at positions y, y+1 — gate is the odd neighbor
        ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(input[y + 1]);
    #else
        ACCUMULATOR_TYPE gate = DECODE_INPUT0_COMPUTE_TYPE(input[y + GLU_STRIDE]);
    #endif
    ACCUMULATOR_TYPE value = DECODE_INPUT0_COMPUTE_TYPE(input[y]);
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

    output[x] = TO_OUTPUT_TYPE(value);
}

#endif  // HAS_DYNAMIC_QUANTIZE
