// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

// Destination-driven scatter reduction (SUM, MEAN, MIN, MAX): one work-group per destination row
// collects the contributing source rows in local memory, so no atomics are needed on the output.
// Preconditions are checked by ScatterElementsUpdateKernelRowReduce::Fits.

#define SUM_MODE 1
#define MIN_MODE 3
#define MAX_MODE 4
#define MEAN_MODE 5

#if REDUCE_MODE == SUM_MODE || REDUCE_MODE == MEAN_MODE
// Same int32 fixed-point representation as the reference kernel; integer accumulation is order independent.
#define ROW_REDUCE_FP_SCALE 65504.0f
#define ROW_REDUCE_FP_SCALE_MAX 2147483648.0f
#define ROW_REDUCE_FP_SCALE_MIN (-ROW_REDUCE_FP_SCALE_MAX)

inline int FUNC(row_reduce_to_int)(OUTPUT_TYPE v) {
    float scaled = convert_float((half)v) * ROW_REDUCE_FP_SCALE;
    scaled = clamp(scaled, ROW_REDUCE_FP_SCALE_MIN, ROW_REDUCE_FP_SCALE_MAX);
    return convert_int_sat_rte(scaled);
}

inline float FUNC(row_reduce_from_int)(int acc) {
    return convert_float(acc) / ROW_REDUCE_FP_SCALE;
}
#endif

KERNEL(scatter_elements_update_row_reduce)(OPTIONAL_SHAPE_INFO_ARG
                   const __global INPUT0_TYPE* data,
                   const __global INPUT1_TYPE* indices,
                   const __global INPUT2_TYPE* updates,
                   __global OUTPUT_TYPE* output)
{
    const uint dest = get_global_id(1);
    const uint lid = get_local_id(0);
    const uint lws = get_local_size(0);

    __local int src_rows[ROW_REDUCE_SRC_ROWS];
    __local int src_count;

    if (lid == 0) {
        src_count = 0;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Collect the source rows scattering into this row; indices are row-uniform, so one element per row.
    for (uint r = lid; r < (uint)ROW_REDUCE_SRC_ROWS; r += lws) {
        int index = (int)indices[INPUT1_GET_INDEX(r, 0, 0, 0)];
        if (index < 0) {
            index += ROW_REDUCE_AXIS_SIZE;
        }
        if ((uint)index == dest) {
            const int pos = atomic_inc(&src_count);
            src_rows[pos] = (int)r;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int n_src = src_count;

    for (uint c = lid; c < (uint)ROW_REDUCE_COLS; c += lws) {
        const uint out_idx = OUTPUT_GET_INDEX(dest, c, 0, 0);
        const uint in_idx = INPUT0_GET_INDEX(dest, c, 0, 0);
#if REDUCE_MODE == SUM_MODE || REDUCE_MODE == MEAN_MODE
        // Rows without contributors are copied as is, without the fixed-point round trip.
        OUTPUT_TYPE val;
        if (n_src == 0) {
            val = TO_OUTPUT_TYPE(data[in_idx]);
        } else {
            // Unsigned accumulation wraps like the reference kernel's atomics, avoiding signed overflow.
            uint acc = USE_INIT_VAL ? as_uint(FUNC_CALL(row_reduce_to_int)(data[in_idx])) : 0u;
            for (int k = 0; k < n_src; ++k) {
                const uint r = (uint)src_rows[k];
                acc += as_uint(FUNC_CALL(row_reduce_to_int)(updates[INPUT2_GET_INDEX(r, c, 0, 0)]));
            }
            val = TO_OUTPUT_TYPE(FUNC_CALL(row_reduce_from_int)(as_int(acc)));
#if REDUCE_MODE == MEAN_MODE
            val /= (n_src + USE_INIT_VAL);
#endif
        }
#elif REDUCE_MODE == MIN_MODE || REDUCE_MODE == MAX_MODE
        OUTPUT_TYPE val;
        int start_k = 0;
        if (USE_INIT_VAL || n_src == 0) {
            val = TO_OUTPUT_TYPE(data[in_idx]);
        } else {
            val = TO_OUTPUT_TYPE(updates[INPUT2_GET_INDEX((uint)src_rows[0], c, 0, 0)]);
            start_k = 1;
        }
        for (int k = start_k; k < n_src; ++k) {
            const uint r = (uint)src_rows[k];
            const OUTPUT_TYPE upd = TO_OUTPUT_TYPE(updates[INPUT2_GET_INDEX(r, c, 0, 0)]);
#if REDUCE_MODE == MIN_MODE
            val = MIN(val, upd);
#else
            val = MAX(val, upd);
#endif
        }
#else
#error "Unsupported REDUCE_MODE in scatter_elements_update_row_reduce"
#endif
        output[out_idx] = ACTIVATION(val, ACTIVATION_PARAMS);
    }
}

#ifdef ROW_REDUCE_FP_SCALE
#undef ROW_REDUCE_FP_SCALE
#undef ROW_REDUCE_FP_SCALE_MAX
#undef ROW_REDUCE_FP_SCALE_MIN
#endif
#undef SUM_MODE
#undef MIN_MODE
#undef MAX_MODE
#undef MEAN_MODE
