// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/bf16_utils.cl"

#ifndef HAS_DYNAMIC_QUANTIZE
#define HAS_DYNAMIC_QUANTIZE 0
#endif
#ifndef DQ_INT8_GS128
#define DQ_INT8_GS128 0
#endif
#ifndef DQ_INT8_PER_TOKEN
#define DQ_INT8_PER_TOKEN 0
#endif
#ifndef DQ_HAS_PRECOMPUTED_REDUCTION
#define DQ_HAS_PRECOMPUTED_REDUCTION 0
#endif
#ifndef DQ_SKIP_THRESHOLD
#define DQ_SKIP_THRESHOLD 0
#endif
#ifndef UNFUSED_OUTPUT_IS_FP
#define UNFUSED_OUTPUT_IS_FP 0
#endif
#ifndef UNFUSED_OUTPUT_TYPE_SIZE
#define UNFUSED_OUTPUT_TYPE_SIZE 0
#endif
#ifndef UNFUSED_OUTPUT_IS_BF16
#define UNFUSED_OUTPUT_IS_BF16 0
#endif

#if HAS_DYNAMIC_QUANTIZE
#include "include/dynamic_quantize_utils.cl"
#endif

#if defined(MVN_SCALAR_REG_CACHE) || !IS_DYNAMIC
__attribute__((reqd_work_group_size(LWS, 1, 1)))
#endif
KERNEL (mvn_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* restrict output
#if HAS_DYNAMIC_QUANTIZE
    , __global OUTPUT1_TYPE* restrict dq_scale
#   if DQ_HAS_PRECOMPUTED_REDUCTION
    , __global OUTPUT2_TYPE* restrict dq_precomp
#   endif
#endif
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
) {
#ifdef MVN_SCALAR_REG_CACHE
#   define MVN_FULL_ITERS (DATA_SET_SIZE / LWS)
#   define MVN_LEFTOVERS  (DATA_SET_SIZE % LWS)

    const uint data_set_idx = get_global_id(1);
    const uint workers_per_data_set = LWS;
    const uint in_data_set_idx = get_local_id(0);
    const uint data_set_size = DATA_SET_SIZE;

    const size_t data_set_offset = (size_t)data_set_idx * (size_t)data_set_size;
    const size_t my_data_offset = data_set_offset + (size_t)in_data_set_idx;

    INPUT0_COMPUTE_TYPE cached_in[MVN_MAX_ITERS];
    float my_sum = 0.0f;

#   if MVN_FULL_ITERS > 0
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        INPUT0_COMPUTE_TYPE val = DECODE_INPUT0_COMPUTE_TYPE(input[my_data_offset + (size_t)i * workers_per_data_set]);
        cached_in[i] = val;
        my_sum += (float)val;
    }
#   endif
#   if MVN_LEFTOVERS > 0
    if (in_data_set_idx < MVN_LEFTOVERS) {
        INPUT0_COMPUTE_TYPE val = DECODE_INPUT0_COMPUTE_TYPE(input[my_data_offset + (size_t)MVN_FULL_ITERS * workers_per_data_set]);
        cached_in[MVN_FULL_ITERS] = val;
        my_sum += (float)val;
    }
#   endif

    my_sum = work_group_reduce_add(my_sum) / data_set_size;

#   if HAS_FUSED_OPS
#       if defined(WITHIN_CHANNELS)
#           if defined(MVN_OUT_BATCH_ONE)
    const uint mvn_b = 0u;
    const uint mvn_f = data_set_idx;
#           else
    const uint out_f_num = (uint)OUTPUT_FEATURE_NUM;
    const uint mvn_b = data_set_idx / out_f_num;
    const uint mvn_f = data_set_idx % out_f_num;
#           endif
    (void)mvn_b;
    (void)mvn_f;
#       else
#           if defined(MVN_OUT_BATCH_ONE)
    const uint mvn_b = 0u;
#           else
    const uint mvn_b = data_set_idx;
#           endif
    (void)mvn_b;
#       endif
#       define MVN_WRITE_ELEM(ITER_OFFSET) \
            FUSED_OPS; \
            output[my_data_offset + (size_t)(ITER_OFFSET)] = FUSED_OPS_RESULT
#   else
#       define MVN_WRITE_ELEM(ITER_OFFSET) \
            output[my_data_offset + (size_t)(ITER_OFFSET)] = TO_OUTPUT_TYPE(ACTIVATION(result, ACTIVATION_PARAMS))
#   endif

#   if NORMALIZE_VARIANCE == 0
#       define MVN_COMPUTE_NORM(VAL) (TO_ACTIVATION_TYPE(VAL) - TO_ACTIVATION_TYPE(my_sum))
#   else
    float my_variance = 0.f;
    float tmp;
#       if MVN_FULL_ITERS > 0
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        tmp = (float)cached_in[i];
        tmp -= my_sum;
        my_variance = fma(tmp, tmp, my_variance);
    }
#       endif
#       if MVN_LEFTOVERS > 0
    if (in_data_set_idx < MVN_LEFTOVERS) {
        tmp = (float)cached_in[MVN_FULL_ITERS];
        tmp -= my_sum;
        my_variance = fma(tmp, tmp, my_variance);
    }
#       endif

    my_variance = work_group_reduce_add(my_variance);
    if (in_data_set_idx == 0) {
        my_variance /= data_set_size;
#       if defined EPS_OUTSIDE_SQRT
        my_variance = native_powr(native_sqrt(my_variance) + (float)EPSILON, -1.f);
#       elif defined EPS_INSIDE_SQRT
        my_variance = native_powr(my_variance + (float)EPSILON, -0.5f);
#       endif
    }
    my_variance = work_group_broadcast(my_variance, 0);
#       define MVN_COMPUTE_NORM(VAL) ((TO_ACTIVATION_TYPE(VAL) - TO_ACTIVATION_TYPE(my_sum)) * TO_ACTIVATION_TYPE(my_variance))
#   endif

#   if HAS_DYNAMIC_QUANTIZE
#       if DQ_SKIP_THRESHOLD > 0
    if (get_global_size(1) <= DQ_SKIP_THRESHOLD) {
        __global UNFUSED_OUTPUT_TYPE* restrict unfused_out = (__global UNFUSED_OUTPUT_TYPE* restrict)output;
        __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
        for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
            uint iteration_in_data_set_offset = i * workers_per_data_set;
            const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
            (void)elem_in_ds;
            ACTIVATION_TYPE result = MVN_COMPUTE_NORM(cached_in[i]);
#           if HAS_FUSED_OPS
            FUSED_OPS;
            const float val_f = (float)FUSED_OPS_RESULT;
#           else
            const float val_f = (float)ACTIVATION(result, ACTIVATION_PARAMS);
#           endif
            unfused_out[my_data_offset + (size_t)iteration_in_data_set_offset] = TO_UNFUSED_OUTPUT_TYPE(val_f);
        }
        return;
    }
#       endif
#       if DQ_INT8_GS128
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = MVN_COMPUTE_NORM(cached_in[i]);
#           if HAS_FUSED_OPS
        FUSED_OPS;
        const float val_f = (float)FUSED_OPS_RESULT;
#           else
        const float val_f = (float)ACTIVATION(result, ACTIVATION_PARAMS);
#           endif
#           if UNFUSED_OUTPUT_IS_FP && UNFUSED_OUTPUT_TYPE_SIZE == 2 && !UNFUSED_OUTPUT_IS_BF16
        half val_h = convert_half(val_f);
        float grp_max = work_group_reduce_max((float)fmax(DQ_I8_MIN_ABS_MAX, fabs(val_h)));
        half max_h = fmax(DQ_I8_MIN_ABS_MAX, convert_half(grp_max));
        half q_scale_h = DQ_I8_SCALE(half, max_h);
        char q_val = convert_char_sat_rte(val_h * q_scale_h);
#           else
        float grp_max = work_group_reduce_max(fmax((float)DQ_I8_MIN_ABS_MAX, fabs(val_f)));
        float max_f = fmax((float)DQ_I8_MIN_ABS_MAX, grp_max);
        float q_scale_f = DQ_I8_SCALE(float, max_f);
        char q_val = convert_char_sat_rte(val_f * q_scale_f);
#           endif
        output[my_data_offset + (size_t)iteration_in_data_set_offset] = q_val;
#           if DQ_HAS_PRECOMPUTED_REDUCTION
        int red = work_group_reduce_add((int)q_val);
#           endif
        if (in_data_set_idx == 0) {
            const size_t s_idx = (size_t)data_set_idx * (size_t)MVN_FULL_ITERS + (size_t)i;
#           if UNFUSED_OUTPUT_IS_FP && UNFUSED_OUTPUT_TYPE_SIZE == 2 && !UNFUSED_OUTPUT_IS_BF16
            dq_scale[s_idx] = TO_OUTPUT1_TYPE(1.0h / q_scale_h);
#           else
            dq_scale[s_idx] = TO_OUTPUT1_TYPE(1.0f / q_scale_f);
#           endif
#           if DQ_HAS_PRECOMPUTED_REDUCTION
            dq_precomp[s_idx] = red;
#           endif
        }
    }
#       elif DQ_INT8_PER_TOKEN
#           if UNFUSED_OUTPUT_IS_FP && UNFUSED_OUTPUT_TYPE_SIZE == 2 && !UNFUSED_OUTPUT_IS_BF16
    half norm_reg[MVN_FULL_ITERS];
    float thread_max = (float)DQ_I8_MIN_ABS_MAX;
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = MVN_COMPUTE_NORM(cached_in[i]);
#               if HAS_FUSED_OPS
        FUSED_OPS;
        const float val_f = (float)FUSED_OPS_RESULT;
#               else
        const float val_f = (float)ACTIVATION(result, ACTIVATION_PARAMS);
#               endif
        half val_h = convert_half(val_f);
        norm_reg[i] = val_h;
        thread_max = fmax(thread_max, (float)fabs(val_h));
    }
    float tok_max = work_group_reduce_max(thread_max);
    half max_h = fmax(DQ_I8_MIN_ABS_MAX, convert_half(tok_max));
    half q_scale_h = DQ_I8_SCALE(half, max_h);
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        char q_val = convert_char_sat_rte(norm_reg[i] * q_scale_h);
        output[my_data_offset + (size_t)(i * workers_per_data_set)] = q_val;
    }
    if (in_data_set_idx == 0) {
        dq_scale[data_set_idx] = TO_OUTPUT1_TYPE(1.0h / q_scale_h);
    }
#           else
    float norm_reg[MVN_FULL_ITERS];
    float thread_max = (float)DQ_I8_MIN_ABS_MAX;
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = MVN_COMPUTE_NORM(cached_in[i]);
#               if HAS_FUSED_OPS
        FUSED_OPS;
        const float val_f = (float)FUSED_OPS_RESULT;
#               else
        const float val_f = (float)ACTIVATION(result, ACTIVATION_PARAMS);
#               endif
        norm_reg[i] = val_f;
        thread_max = fmax(thread_max, fabs(val_f));
    }
    float tok_max = work_group_reduce_max(thread_max);
    float max_f = fmax((float)DQ_I8_MIN_ABS_MAX, tok_max);
    float q_scale_f = DQ_I8_SCALE(float, max_f);
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        char q_val = convert_char_sat_rte(norm_reg[i] * q_scale_f);
        output[my_data_offset + (size_t)(i * workers_per_data_set)] = q_val;
    }
    if (in_data_set_idx == 0) {
        dq_scale[data_set_idx] = TO_OUTPUT1_TYPE(1.0f / q_scale_f);
    }
#           endif
#       endif
#   else
#       if MVN_FULL_ITERS > 0
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = MVN_COMPUTE_NORM(cached_in[i]);
        MVN_WRITE_ELEM(iteration_in_data_set_offset);
    }
#       endif
#       if MVN_LEFTOVERS > 0
    if (in_data_set_idx < MVN_LEFTOVERS) {
        uint iteration_in_data_set_offset = (uint)MVN_FULL_ITERS * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = MVN_COMPUTE_NORM(cached_in[MVN_FULL_ITERS]);
        MVN_WRITE_ELEM(iteration_in_data_set_offset);
    }
#       endif
#   endif

#   undef MVN_COMPUTE_NORM
#   undef MVN_WRITE_ELEM
#   undef MVN_LEFTOVERS
#   undef MVN_FULL_ITERS
#elif !HAS_DYNAMIC_QUANTIZE
    const uint data_set_idx = get_global_id(1);     // in processing of which data set this WI participates?
    const uint workers_per_data_set = LWS;          // how many WI participates in processing of one data set
    const uint in_data_set_idx = get_global_id(0);  // this WI's id in group of items processing single data set
    const uint data_set_size = DATA_SET_SIZE;       // how many elements are in one data set
    const uint data_sets_count = DATA_SETS_COUNT;   // how many data sets are in the processing payload
    const uint items_num = data_set_size / workers_per_data_set;
    const uint leftovers = data_set_size % workers_per_data_set;

    const uint data_set_offset = data_set_idx * data_set_size;
    const uint my_data_offset = data_set_offset + in_data_set_idx;
    uint iters_num = items_num;
    if (in_data_set_idx < leftovers)
        ++iters_num;

    float my_sum = 0;
    float tmp;

#ifdef MVN_CACHE_ITERS
    // This work item's whole slice of the data set fits in registers, so the mean, variance
    // and normalize loops share a single pass over global memory. What is cached is the decoded
    // value, and every supported input type (f16, bf16, f32, i8, u8) is exactly representable in
    // float, so the cached values are bit-exact.
    float cached[MVN_CACHE_ITERS];
#   define MVN_LOAD(i) cached[i]
#   pragma unroll
    for (uint i = 0; i < MVN_CACHE_ITERS; ++i) {
        if (i >= iters_num)
            continue;
        cached[i] = DECODE_INPUT0_COMPUTE_TYPE(input[my_data_offset + i * workers_per_data_set]);
    }
#   pragma unroll
    for (uint i = 0; i < MVN_CACHE_ITERS; ++i) {
        if (i >= iters_num)
            continue;
        my_sum += cached[i];
    }
#else
#   define MVN_LOAD(i) DECODE_INPUT0_COMPUTE_TYPE(input[my_data_offset + i * workers_per_data_set])
    //each WI reads items_num consecutive items from batch*feature
    for (uint i=0; i<iters_num; ++i)
    {
        my_sum += DECODE_INPUT0_COMPUTE_TYPE(input[my_data_offset + i * workers_per_data_set]);
    }
#endif

    my_sum = work_group_reduce_add(my_sum) / data_set_size;

#if NORMALIZE_VARIANCE == 0
#ifdef MVN_CACHE_ITERS
#   pragma unroll
    for (uint i = 0; i < MVN_CACHE_ITERS; ++i) {
        if (i >= iters_num)
            continue;
#else
    for (uint i=0; i<iters_num; ++i) {
#endif
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        ACTIVATION_TYPE result = TO_ACTIVATION_TYPE(MVN_LOAD(i)) - TO_ACTIVATION_TYPE(my_sum);
#   if HAS_FUSED_OPS
        FUSED_OPS;
        output[my_data_offset + iteration_in_data_set_offset] = FUSED_OPS_RESULT;
#   else
        output[my_data_offset + iteration_in_data_set_offset] = TO_OUTPUT_TYPE(ACTIVATION(result, ACTIVATION_PARAMS));
#   endif
    }
#else

    float my_variance = 0.f;
#ifdef MVN_CACHE_ITERS
#   pragma unroll
    for (uint i = 0; i < MVN_CACHE_ITERS; ++i) {
        if (i >= iters_num)
            continue;
        tmp = cached[i] - my_sum;
        my_variance = fma(tmp, tmp, my_variance);
    }
#else
    //each WI reads items_num consecutive items from batch*feature
    for (uint i=0; i<iters_num; ++i)
    {
        tmp = DECODE_INPUT0_COMPUTE_TYPE(input[my_data_offset + i * workers_per_data_set]);
        tmp -= my_sum;
        my_variance = fma(tmp, tmp, my_variance);
    }
#endif

    my_variance = work_group_reduce_add(my_variance);

    if (in_data_set_idx == 0)
    {
        my_variance /= data_set_size;

#   if defined EPS_OUTSIDE_SQRT
        my_variance = native_powr(native_sqrt(my_variance) + (float)EPSILON, -1.f);
#   elif defined EPS_INSIDE_SQRT
        my_variance = native_powr(my_variance + (float)EPSILON, -0.5f);
#   endif
    }

    my_variance = work_group_broadcast(my_variance, 0);

#ifdef MVN_CACHE_ITERS
#   pragma unroll
    for (uint i = 0; i < MVN_CACHE_ITERS; ++i) {
        if (i >= iters_num)
            continue;
#else
    for (uint i=0; i<iters_num; ++i) {
#endif
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        ACTIVATION_TYPE result = (TO_ACTIVATION_TYPE(MVN_LOAD(i)) - TO_ACTIVATION_TYPE(my_sum)) * TO_ACTIVATION_TYPE(my_variance);
#   if HAS_FUSED_OPS
        FUSED_OPS;
        output[my_data_offset + iteration_in_data_set_offset] = FUSED_OPS_RESULT;
#   else
        output[my_data_offset + iteration_in_data_set_offset] = TO_OUTPUT_TYPE(ACTIVATION(result, ACTIVATION_PARAMS));
#   endif
    }
#endif

#undef MVN_LOAD
#endif
}
