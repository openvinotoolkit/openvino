// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// SliceScatter reference kernel.
// Dispatched over updates (INPUT1) dimensions.
// Before this kernel runs, data is already copied to output.

#include "include/batch_headers/fetch_data.cl"

#define BRING_INTO_RANGE(VAL, MAX) \
    clamp((long)VAL < 0l ? (long)VAL + (long)MAX : (long)VAL, 0l, (long)MAX-1l);

// Per-axis arrays are always filled for at least 4 entries (see LOAD_BUFFER) and indexed up to dim 3,
// so they must not be sized by INPUT0_DIMS alone (out-of-bounds for rank < 4).
#if INPUT0_DIMS < 4
#define SS_ARR_SIZE 4
#else
#define SS_ARR_SIZE INPUT0_DIMS
#endif

#if INPUT0_DIMS < 5
#define LOAD_BUFFER(in_prefix, out_name)  \
    long out_name[SS_ARR_SIZE];           \
    out_name[0] = in_prefix##_VAL0;       \
    out_name[1] = in_prefix##_VAL1;       \
    out_name[2] = in_prefix##_VAL2;       \
    out_name[3] = in_prefix##_VAL3;
#else
#define LOAD_BUFFER(in_prefix, out_name)  \
    long out_name[SS_ARR_SIZE];           \
    out_name[0] = in_prefix##_VAL0;       \
    out_name[1] = in_prefix##_VAL1;       \
    out_name[2] = in_prefix##_VAL2;       \
    out_name[3] = in_prefix##_VAL3;       \
    out_name[4] = in_prefix##_VAL4;
#endif

KERNEL(slice_scatter_ref)(OPTIONAL_SHAPE_INFO_ARG
                          const __global INPUT0_TYPE* restrict data,
                          const __global INPUT1_TYPE* restrict updates,
                          START_BUFFER
                          STEP_BUFFER
                          AXES_BUFFER
                          __global OUTPUT_TYPE* restrict output)
{
    LOAD_BUFFER(START, start_buff);
    LOAD_BUFFER(STEP, step_buff);
    LOAD_BUFFER(AXES, axes_buff);

    long slice_step[SS_ARR_SIZE];
    long slice_start[SS_ARR_SIZE];

    unroll_for(int i = 0; i < SS_ARR_SIZE; ++i) {
        slice_step[i] = 1;
        slice_start[i] = 0;
    }

    unroll_for(int i = 0; i < (AXES_BUFFER_SIZE < INPUT0_DIMS ? AXES_BUFFER_SIZE : INPUT0_DIMS); ++i) {
        const long axis = axes_buff[i];
        if (axis < 0 || axis >= INPUT0_DIMS)
            continue;
        slice_step[axis] = step_buff[i];
        slice_start[axis] = start_buff[i];
    }

    // Global IDs map to updates (INPUT1) dimensions
    const long upd_dim0 = get_global_id(0);   // batch
    const long upd_dim1 = get_global_id(1);   // feature
    const long slice_begin_dim0 = BRING_INTO_RANGE(slice_start[0], INPUT0_BATCH_NUM);
    const long slice_begin_dim1 = BRING_INTO_RANGE(slice_start[1], INPUT0_FEATURE_NUM);

#if INPUT0_DIMS <= 4
    const long slice_begin_dim2 = BRING_INTO_RANGE(slice_start[2], INPUT0_SIZE_Y);
    const long slice_begin_dim3 = BRING_INTO_RANGE(slice_start[3], INPUT0_SIZE_X);
    const long upd_dim23 = get_global_id(2);
    const long upd_dim2 = upd_dim23 / INPUT1_SIZE_X;
    const long upd_dim3 = upd_dim23 % INPUT1_SIZE_X;
    const long updates_index = INPUT1_GET_INDEX(upd_dim0, upd_dim1, upd_dim2, upd_dim3);
    const long output_index = OUTPUT_GET_INDEX(
        slice_begin_dim0 + upd_dim0 * slice_step[0],
        slice_begin_dim1 + upd_dim1 * slice_step[1],
        slice_begin_dim2 + upd_dim2 * slice_step[2],
        slice_begin_dim3 + upd_dim3 * slice_step[3]);
#elif INPUT0_DIMS == 5
    const long slice_begin_dim2 = BRING_INTO_RANGE(slice_start[2], INPUT0_SIZE_Z);
    const long slice_begin_dim3 = BRING_INTO_RANGE(slice_start[3], INPUT0_SIZE_Y);
    const long slice_begin_dim4 = BRING_INTO_RANGE(slice_start[4], INPUT0_SIZE_X);
    const long upd_dim234 = get_global_id(2);
    const long upd_dim4 = upd_dim234 % INPUT1_SIZE_X;
    const long upd_dim23 = upd_dim234 / INPUT1_SIZE_X;
    const long upd_dim3 = upd_dim23 % INPUT1_SIZE_Y;
    const long upd_dim2 = upd_dim23 / INPUT1_SIZE_Y;
    const long updates_index = INPUT1_GET_INDEX(upd_dim0, upd_dim1, upd_dim2, upd_dim3, upd_dim4);
    const long output_index = OUTPUT_GET_INDEX(
        slice_begin_dim0 + upd_dim0 * slice_step[0],
        slice_begin_dim1 + upd_dim1 * slice_step[1],
        slice_begin_dim2 + upd_dim2 * slice_step[2],
        slice_begin_dim3 + upd_dim3 * slice_step[3],
        slice_begin_dim4 + upd_dim4 * slice_step[4]);
#endif

    output[output_index] = updates[updates_index];
}

#undef SS_ARR_SIZE
#undef LOAD_BUFFER
#undef BRING_INTO_RANGE
