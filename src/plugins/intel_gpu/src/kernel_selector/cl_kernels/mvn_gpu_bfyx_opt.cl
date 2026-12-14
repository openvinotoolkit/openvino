// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

#if defined(MVN_SCALAR_REG_CACHE) || !IS_DYNAMIC
__attribute__((reqd_work_group_size(LWS, 1, 1)))
#endif
KERNEL (mvn_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* restrict output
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
#       if MVN_FULL_ITERS > 0
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = TO_ACTIVATION_TYPE(cached_in[i]) - TO_ACTIVATION_TYPE(my_sum);
        MVN_WRITE_ELEM(iteration_in_data_set_offset);
    }
#       endif
#       if MVN_LEFTOVERS > 0
    if (in_data_set_idx < MVN_LEFTOVERS) {
        uint iteration_in_data_set_offset = (uint)MVN_FULL_ITERS * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = TO_ACTIVATION_TYPE(cached_in[MVN_FULL_ITERS]) - TO_ACTIVATION_TYPE(my_sum);
        MVN_WRITE_ELEM(iteration_in_data_set_offset);
    }
#       endif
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

#       if MVN_FULL_ITERS > 0
    __attribute__((opencl_unroll_hint(MVN_FULL_ITERS)))
    for (uint i = 0; i < MVN_FULL_ITERS; ++i) {
        uint iteration_in_data_set_offset = i * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = (TO_ACTIVATION_TYPE(cached_in[i]) - TO_ACTIVATION_TYPE(my_sum)) * TO_ACTIVATION_TYPE(my_variance);
        MVN_WRITE_ELEM(iteration_in_data_set_offset);
    }
#       endif
#       if MVN_LEFTOVERS > 0
    if (in_data_set_idx < MVN_LEFTOVERS) {
        uint iteration_in_data_set_offset = (uint)MVN_FULL_ITERS * workers_per_data_set;
        const uint elem_in_ds = in_data_set_idx + iteration_in_data_set_offset;
        (void)elem_in_ds;
        ACTIVATION_TYPE result = (TO_ACTIVATION_TYPE(cached_in[MVN_FULL_ITERS]) - TO_ACTIVATION_TYPE(my_sum)) * TO_ACTIVATION_TYPE(my_variance);
        MVN_WRITE_ELEM(iteration_in_data_set_offset);
    }
#       endif
#   endif

#   undef MVN_WRITE_ELEM
#   undef MVN_LEFTOVERS
#   undef MVN_FULL_ITERS
#else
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
