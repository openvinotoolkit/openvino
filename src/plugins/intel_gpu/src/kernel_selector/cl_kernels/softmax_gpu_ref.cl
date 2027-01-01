// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

#if !IS_DYNAMIC
REQD_SUB_GROUP_SIZE(16)
#endif
KERNEL(softmax)(
    OPTIONAL_SHAPE_INFO_ARG
    __global INPUT0_TYPE* input,
#ifdef IS_DYNAMIC
    __global ACCUMULATOR_TYPE* tmp_buffer,
#endif
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
) {
    const uint lane = ROW_WORKERS > 1 ? get_local_id(0) : 0;
    uint cls = 0;
#if INPUT0_SIMPLE == 1
    const uint row = ROW_WORKERS > 1 ? get_group_id(0) : get_global_id(0);
#if INPUT0_DIMS == 5
    const uint other0 = row % INPUT0_OTHER0_SIZE;
    const uint other2 = row / INPUT0_OTHER0_SIZE;
#else
    const uint other0 = row;
    const uint other2 = 0;
#endif
    const uint other1 = get_global_id(1);
    const uint other3  = get_global_id(2);

    const uint in_depth_offset  = other3*INPUT0_OTHER3_PITCH + other2*INPUT0_OTHER2_PITCH + other1*INPUT0_OTHER1_PITCH + other0*INPUT0_OTHER0_PITCH + INPUT0_OFFSET;
    const uint out_depth_offset = other3*OUTPUT_OTHER3_PITCH + other2*OUTPUT_OTHER2_PITCH + other1*OUTPUT_OTHER1_PITCH + other0*OUTPUT_OTHER0_PITCH + OUTPUT_OFFSET;
#else // blocked format
    const uint no_offset = 0;
    uint *b_offset, *f_offset, *z_offset, *y_offset, *x_offset;
    b_offset = f_offset = z_offset = y_offset = x_offset = &no_offset;

#if SOFTMAX_DIM_X
    x_offset = &cls;

    const uint b = get_global_id(2);
    const uint f = get_global_id(1);
    const uint z = (uint)get_global_id(0) % INPUT0_SIZE_Z;
    const uint y = (uint)get_global_id(0) / INPUT0_SIZE_Z;
    const uint x = 0;
#elif SOFTMAX_DIM_Y
    y_offset = &cls;

    const uint b = get_global_id(2);
    const uint f = get_global_id(1);
    const uint z = (uint)get_global_id(0) / INPUT0_SIZE_X;
    const uint y = 0;
    const uint x = (uint)get_global_id(0) % INPUT0_SIZE_X;
#elif SOFTMAX_DIM_Z
    z_offset = &cls;

    const uint b = get_global_id(2);
    const uint f = get_global_id(1);
    const uint z = 0;
    const uint y = (uint)get_global_id(0) / INPUT0_SIZE_X;
    const uint x = (uint)get_global_id(0) % INPUT0_SIZE_X;
#elif SOFTMAX_DIM_FEATURE
    f_offset = &cls;

    const uint b = get_global_id(2);
    const uint f = 0;
    const uint z = (uint)get_global_id(0) / INPUT0_SIZE_X;
    const uint y = get_global_id(1);
    const uint x = (uint)get_global_id(0) % INPUT0_SIZE_X;
#elif SOFTMAX_DIM_BATCH
    b_offset = &cls;

    const uint b = 0;
    const uint f = get_global_id(2);
    const uint z = (uint)get_global_id(0) / INPUT0_SIZE_X;
    const uint y = get_global_id(1);
    const uint x = (uint)get_global_id(0) % INPUT0_SIZE_X;
#else
#error Wrong axis
#endif
#endif

    const size_t class_num = INPUT0_CLASS_NUM;
    ACCUMULATOR_TYPE max_value = TO_ACCUMULATOR_TYPE(INPUT0_VAL_MIN);
#if IS_DYNAMIC
    #define TMP_INDEX(i) ((i) * INPUT0_CLASS_PITCH)
    __global ACCUMULATOR_TYPE* data = tmp_buffer + in_depth_offset;
#else
    #define TMP_INDEX(i) ((i) / ROW_WORKERS)
    ACCUMULATOR_TYPE data[CEIL_DIV(INPUT0_CLASS_NUM, ROW_WORKERS)];
#endif
    for (cls = lane; cls < class_num; cls += ROW_WORKERS) {
#if INPUT0_SIMPLE == 1
        const uint index = in_depth_offset + cls*INPUT0_CLASS_PITCH;
#else
#if INPUT0_DIMS == 5
        const uint index = INPUT0_GET_INDEX(b + *b_offset, f + *f_offset, z + *z_offset, y + *y_offset, x + *x_offset);
#else
        const uint index = INPUT0_GET_INDEX(b + *b_offset, f + *f_offset, y + *y_offset, x + *x_offset);
#endif
#endif
        ACCUMULATOR_TYPE in = DECODE_INPUT0_COMPUTE_TYPE(input[index]);
        max_value = max(max_value, in);
        data[TMP_INDEX(cls)] = in;
    }

#if ROW_WORKERS > 1
    __local ACCUMULATOR_TYPE partial_max[ROW_WORKERS];
    partial_max[lane] = max_value;
    for (uint stride = ROW_WORKERS / 2; stride > 0; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride)
            partial_max[lane] = max(partial_max[lane], partial_max[lane + stride]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    max_value = partial_max[0];
#endif

    // TODO: currently we calculate on float32 because it's lot of "add" operation and it stuck on the value "8192.0f"
    ACCUMULATOR_TYPE denominator = 0.0;
    for (cls = lane; cls < class_num; cls += ROW_WORKERS) {
        ACCUMULATOR_TYPE t = native_exp(data[TMP_INDEX(cls)] - max_value);
        denominator += t;
#if !LOG_SOFTMAX
        data[TMP_INDEX(cls)] = t;
#endif
    }
#if ROW_WORKERS > 1
    __local ACCUMULATOR_TYPE partial_sum[ROW_WORKERS];
    partial_sum[lane] = denominator;
    for (uint stride = ROW_WORKERS / 2; stride > 0; stride /= 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride)
            partial_sum[lane] += partial_sum[lane + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    denominator = partial_sum[0];
#endif
#if LOG_SOFTMAX
    // LogSoftmax keeps x instead of exp(x - max) and writes (x - max) - log(sum(exp(x - max))).
    // log(softmax(x)) would give -inf as soon as softmax(x) underflows, e.g. for x - max < -17.3 in f16.
    const ACCUMULATOR_TYPE log_denominator = log(denominator);
#endif

    for (cls = lane; cls < class_num; cls += ROW_WORKERS) {
#if LOG_SOFTMAX
        const ACCUMULATOR_TYPE res = data[TMP_INDEX(cls)] - max_value - log_denominator;
#else
        const ACCUMULATOR_TYPE res = data[TMP_INDEX(cls)] / denominator;
#endif
#if INPUT0_SIMPLE == 1
        const uint output_idx = out_depth_offset + cls*OUTPUT_CLASS_PITCH;
#else
#if INPUT0_DIMS == 5
        const uint output_idx = OUTPUT_GET_INDEX(b + *b_offset, f + *f_offset, z + *z_offset, y + *y_offset, x + *x_offset);
#else
        const uint output_idx = OUTPUT_GET_INDEX(b + *b_offset, f + *f_offset, y + *y_offset, x + *x_offset);
#endif
#endif
#if HAS_FUSED_OPS
        FUSED_OPS;
        output[output_idx] = FUSED_OPS_RESULT;
#else
        output[output_idx] = TO_OUTPUT_TYPE(ACTIVATION(res, ACTIVATION_PARAMS));
#endif
    }
}
