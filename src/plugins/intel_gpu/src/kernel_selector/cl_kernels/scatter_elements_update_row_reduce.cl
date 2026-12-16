// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/scatter_elements_update_common.cl"

// Destination-driven scatter reduction (SUM, MEAN, MIN, MAX, PROD): one work-group per destination
// slice along AXIS_VALUE collects the contributing source slices in strictly ascending index order
// using work-group prefix scan in local memory, avoiding atomics and preserving deterministic
// accumulation order across all data types and reduction modes. Supports both static and dynamic
// (shape-agnostic) shapes, chunking local-memory scans when source-axis length exceeds ROW_REDUCE_LOCAL_CAP.

#if AXIS_VALUE == 0
    #define ASSIGN_SCAN_INDEX(index) sb = (index)
    #define SRC_AXIS_SIZE            INPUT1_BATCH_NUM
#elif AXIS_VALUE == 1
    #define ASSIGN_SCAN_INDEX(index) sf = (index)
    #define SRC_AXIS_SIZE            INPUT1_FEATURE_NUM
#endif
#if OUTPUT_DIMS == 4
    #define SCAN_ORDER          sb, sf, sy, sx
    #define DECLARE_COORDS      uint b = 0, f = 0, y = 0, x = 0;
    #define DECLARE_SCAN_COORDS uint sb = 0, sf = 0, sy = 0, sx = 0;
    #if AXIS_VALUE == 2
        #define ASSIGN_SCAN_INDEX(index) sy = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_Y
    #elif AXIS_VALUE == 3
        #define ASSIGN_SCAN_INDEX(index) sx = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_X
    #endif
#elif OUTPUT_DIMS == 5
    #define SCAN_ORDER          sb, sf, sz, sy, sx
    #define DECLARE_COORDS      uint b = 0, f = 0, z = 0, y = 0, x = 0;
    #define DECLARE_SCAN_COORDS uint sb = 0, sf = 0, sz = 0, sy = 0, sx = 0;
    #if AXIS_VALUE == 2
        #define ASSIGN_SCAN_INDEX(index) sz = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_Z
    #elif AXIS_VALUE == 3
        #define ASSIGN_SCAN_INDEX(index) sy = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_Y
    #elif AXIS_VALUE == 4
        #define ASSIGN_SCAN_INDEX(index) sx = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_X
    #endif
#elif OUTPUT_DIMS == 6
    #define SCAN_ORDER          sb, sf, sw, sz, sy, sx
    #define DECLARE_COORDS      uint b = 0, f = 0, w = 0, z = 0, y = 0, x = 0;
    #define DECLARE_SCAN_COORDS uint sb = 0, sf = 0, sw = 0, sz = 0, sy = 0, sx = 0;
    #if AXIS_VALUE == 2
        #define ASSIGN_SCAN_INDEX(index) sw = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_W
    #elif AXIS_VALUE == 3
        #define ASSIGN_SCAN_INDEX(index) sz = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_Z
    #elif AXIS_VALUE == 4
        #define ASSIGN_SCAN_INDEX(index) sy = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_Y
    #elif AXIS_VALUE == 5
        #define ASSIGN_SCAN_INDEX(index) sx = (index)
        #define SRC_AXIS_SIZE            INPUT1_SIZE_X
    #endif
#endif

#if AXIS_VALUE == OUTPUT_DIMS - 1
    #define DECODE_X(rem)  x = dest;
    #define CHECK_X_BOUNDS true
#else
    #define DECODE_X(rem)  x = (rem) % (uint)OUTPUT_SIZE_X; (rem) /= (uint)OUTPUT_SIZE_X;
    #define CHECK_X_BOUNDS (x < (uint)INPUT2_SIZE_X)
#endif

#if AXIS_VALUE == OUTPUT_DIMS - 2
    #define DECODE_Y(rem)  y = dest;
    #define CHECK_Y_BOUNDS true
#else
    #define DECODE_Y(rem)  y = (rem) % (uint)OUTPUT_SIZE_Y; (rem) /= (uint)OUTPUT_SIZE_Y;
    #define CHECK_Y_BOUNDS (y < (uint)INPUT2_SIZE_Y)
#endif

#if OUTPUT_DIMS >= 5
    #if AXIS_VALUE == OUTPUT_DIMS - 3
        #define DECODE_Z(rem)  z = dest;
        #define CHECK_Z_BOUNDS true
    #else
        #define DECODE_Z(rem)  z = (rem) % (uint)OUTPUT_SIZE_Z; (rem) /= (uint)OUTPUT_SIZE_Z;
        #define CHECK_Z_BOUNDS (z < (uint)INPUT2_SIZE_Z)
    #endif
#else
    #define DECODE_Z(rem)
    #define CHECK_Z_BOUNDS true
#endif

#if OUTPUT_DIMS >= 6
    #if AXIS_VALUE == 2
        #define DECODE_W(rem)  w = dest;
        #define CHECK_W_BOUNDS true
    #else
        #define DECODE_W(rem)  w = (rem) % (uint)OUTPUT_SIZE_W; (rem) /= (uint)OUTPUT_SIZE_W;
        #define CHECK_W_BOUNDS (w < (uint)INPUT2_SIZE_W)
    #endif
#else
    #define DECODE_W(rem)
    #define CHECK_W_BOUNDS true
#endif

#if AXIS_VALUE == 1
    #define DECODE_F(rem)  f = dest;
    #define CHECK_F_BOUNDS true
#elif AXIS_VALUE == 0
    #define DECODE_F(rem)  f = (rem);
    #define CHECK_F_BOUNDS (f < (uint)INPUT2_FEATURE_NUM)
#else
    #define DECODE_F(rem)  f = (rem) % (uint)OUTPUT_FEATURE_NUM; (rem) /= (uint)OUTPUT_FEATURE_NUM;
    #define CHECK_F_BOUNDS (f < (uint)INPUT2_FEATURE_NUM)
#endif

#if AXIS_VALUE == 0
    #define DECODE_B(rem)  b = dest;
    #define CHECK_B_BOUNDS true
#else
    #define DECODE_B(rem)  b = (rem);
    #define CHECK_B_BOUNDS (b < (uint)INPUT2_BATCH_NUM)
#endif

#define DECODE_SLICE_COORDS(c_idx) \
    {                              \
        uint rem = (c_idx);        \
        DECODE_X(rem)              \
        DECODE_Y(rem)              \
        DECODE_Z(rem)              \
        DECODE_W(rem)              \
        DECODE_F(rem)              \
        DECODE_B(rem)              \
    }

#define IN_UPDATE_BOUNDS \
    (CHECK_X_BOUNDS && CHECK_Y_BOUNDS && CHECK_Z_BOUNDS && CHECK_W_BOUNDS && CHECK_F_BOUNDS && CHECK_B_BOUNDS)

// Shared reduction helpers used by both the single-pass and chunked paths.
// Floating-point SUM/MEAN accumulates in float in ascending source-row order for determinism,
// full f16 range (no int32 fixed-point clamp at +/-32768), and reduced rounding error.
#if REDUCE_MODE == SUM_MODE || REDUCE_MODE == MEAN_MODE
    #if INPUT0_IS_FP
        #define ROW_REDUCE_DECL_AND_INIT_ACC(active_init, init_expr) \
            float acc = (active_init) ? convert_float(init_expr) : 0.0f;
        #define ROW_REDUCE_ACCUMULATE(upd_val) acc += convert_float(upd_val);
        #if REDUCE_MODE == MEAN_MODE
            #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib)                        \
                if ((n_contrib) == 0) {                                                           \
                    (out_val) = (fallback_expr);                                                  \
                } else {                                                                          \
                    (out_val) = TO_INPUT0_TYPE(acc / (float)((n_contrib) + USE_INIT_VAL));        \
                }
        #else
            #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib) \
                if ((n_contrib) == 0) {                                    \
                    (out_val) = (fallback_expr);                           \
                } else {                                                   \
                    (out_val) = TO_INPUT0_TYPE(acc);                       \
                }
        #endif
    #else
        #define ROW_REDUCE_DECL_AND_INIT_ACC(active_init, init_expr) \
            uint acc = (active_init) ? as_uint((int)(init_expr)) : 0u;
        #define ROW_REDUCE_ACCUMULATE(upd_val) acc += as_uint((int)(upd_val));
        #if REDUCE_MODE == MEAN_MODE
            #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib)                                         \
                if ((n_contrib) == 0) {                                                                            \
                    (out_val) = (fallback_expr);                                                                   \
                } else {                                                                                           \
                    (out_val) = TO_INPUT0_TYPE(FUNC_CALL(scatter_int_floor_div)(as_int(acc), (n_contrib) + USE_INIT_VAL)); \
                }
        #else
            #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib) \
                if ((n_contrib) == 0) {                                    \
                    (out_val) = (fallback_expr);                           \
                } else {                                                   \
                    (out_val) = TO_INPUT0_TYPE(as_int(acc));               \
                }
        #endif
    #endif
#elif REDUCE_MODE == PROD_MODE
    #if INPUT0_IS_FP
        #define ROW_REDUCE_DECL_AND_INIT_ACC(active_init, init_expr) \
            INPUT0_TYPE acc = (active_init) ? (init_expr) : (INPUT0_TYPE)1;
        #define ROW_REDUCE_ACCUMULATE(upd_val) acc *= (upd_val);
        #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib) \
            if ((n_contrib) == 0) {                                    \
                (out_val) = (fallback_expr);                           \
            } else {                                                   \
                (out_val) = acc;                                       \
            }
    #else
        #define ROW_REDUCE_DECL_AND_INIT_ACC(active_init, init_expr) \
            uint acc = (active_init) ? as_uint((int)(init_expr)) : 1u;
        #define ROW_REDUCE_ACCUMULATE(upd_val) acc *= as_uint((int)(upd_val));
        #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib) \
            if ((n_contrib) == 0) {                                    \
                (out_val) = (fallback_expr);                           \
            } else {                                                   \
                (out_val) = TO_INPUT0_TYPE(as_int(acc));               \
            }
    #endif
#elif REDUCE_MODE == MIN_MODE || REDUCE_MODE == MAX_MODE
    #define ROW_REDUCE_DECL_AND_INIT_ACC(active_init, init_expr) \
        bool has_val = (active_init);                            \
        INPUT0_TYPE acc = has_val ? (init_expr) : (INPUT0_TYPE)0;
    #if REDUCE_MODE == MIN_MODE
        #define ROW_REDUCE_ACCUMULATE(upd_val) \
            if (!has_val) {                    \
                acc = (upd_val);               \
                has_val = true;                \
            } else {                           \
                acc = MIN(acc, (upd_val));     \
            }
    #else
        #define ROW_REDUCE_ACCUMULATE(upd_val) \
            if (!has_val) {                    \
                acc = (upd_val);               \
                has_val = true;                \
            } else {                           \
                acc = MAX(acc, (upd_val));     \
            }
    #endif
    #define ROW_REDUCE_FINALIZE(out_val, fallback_expr, n_contrib) \
        (out_val) = has_val ? acc : (fallback_expr);
#else
    #error "Unsupported REDUCE_MODE in scatter_elements_update_row_reduce"
#endif

// Collect matching source indices in [r_start, r_end) in strictly ascending order into src_rows[0..out_count).
#define SCAN_MATCHING_ROWS(r_start, r_end, out_count)                                \
    {                                                                                \
        DECLARE_SCAN_COORDS                                                          \
        (out_count) = 0;                                                             \
        for (uint r_block = (r_start); r_block < (r_end); r_block += lws) {          \
            const uint r = r_block + lid;                                            \
            int match = 0;                                                           \
            if (r < (r_end)) {                                                       \
                ASSIGN_SCAN_INDEX(r);                                                \
                int index = (int)indices[GET_INDICES_INDEX(SCAN_ORDER)];             \
                if (index < 0) {                                                     \
                    index += (int)axis_size;                                         \
                }                                                                    \
                match = ((uint)index == dest) ? 1 : 0;                               \
            }                                                                        \
            const int offset = work_group_scan_exclusive_add(match);                 \
            if (match) {                                                             \
                src_rows[(out_count) + offset] = (int)r;                             \
            }                                                                        \
            (out_count) += work_group_broadcast(offset + match, lws - 1u, 0u, 0u);   \
        }                                                                            \
    }

KERNEL(scatter_elements_update_row_reduce)(OPTIONAL_SHAPE_INFO_ARG
                   const __global INPUT0_TYPE* data,
                   const __global INPUT1_TYPE* indices,
                   const __global INPUT2_TYPE* updates,
                   __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
                   , FUSED_OPS_DECLS
#endif
                   , __local int* src_rows
)
{
    const uint dest = get_global_id(1);
    const uint lid = get_local_id(0);
    const uint lws = get_local_size(0);
    const uint axis_size = (uint)AXIS_SIZE;

    const bool indices_non_empty = (INPUT1_BATCH_NUM > 0) && (INPUT1_FEATURE_NUM > 0) &&
                                   (INPUT1_SIZE_Y > 0) && (INPUT1_SIZE_X > 0)
#if OUTPUT_DIMS >= 5
                                   && (INPUT1_SIZE_Z > 0)
#endif
#if OUTPUT_DIMS >= 6
                                   && (INPUT1_SIZE_W > 0)
#endif
                                   ;
    const uint src_axis_size = indices_non_empty ? (uint)SRC_AXIS_SIZE : 0u;

    uint cols = 1u;
#if AXIS_VALUE != 0
    cols *= (uint)OUTPUT_BATCH_NUM;
#endif
#if AXIS_VALUE != 1
    cols *= (uint)OUTPUT_FEATURE_NUM;
#endif
#if OUTPUT_DIMS >= 6 && AXIS_VALUE != 2
    cols *= (uint)OUTPUT_SIZE_W;
#endif
#if OUTPUT_DIMS >= 5 && AXIS_VALUE != (OUTPUT_DIMS - 3)
    cols *= (uint)OUTPUT_SIZE_Z;
#endif
#if AXIS_VALUE != (OUTPUT_DIMS - 2)
    cols *= (uint)OUTPUT_SIZE_Y;
#endif
#if AXIS_VALUE != (OUTPUT_DIMS - 1)
    cols *= (uint)OUTPUT_SIZE_X;
#endif

    if (src_axis_size <= (uint)ROW_REDUCE_LOCAL_CAP) {
        int n_src;
        SCAN_MATCHING_ROWS(0u, src_axis_size, n_src)
        barrier(CLK_LOCAL_MEM_FENCE);

        for (uint c = lid; c < cols; c += lws) {
            DECLARE_COORDS
            DECODE_SLICE_COORDS(c)

            const uint out_idx = GET_OUTPUT_INDEX(ORDER);
            const uint in_idx = GET_INPUT_INDEX(ORDER);
            const int effective_n_src = IN_UPDATE_BOUNDS ? n_src : 0;
            ROW_REDUCE_DECL_AND_INIT_ACC(effective_n_src > 0 && USE_INIT_VAL, data[in_idx])
            for (int k = 0; k < effective_n_src; ++k) {
                const uint r = (uint)src_rows[k];
                ASSIGN_INDEX(r);
                const INPUT0_TYPE upd = updates[GET_UPDATES_INDEX(ORDER)];
                ROW_REDUCE_ACCUMULATE(upd)
            }
            INPUT0_TYPE val;
            ROW_REDUCE_FINALIZE(val, data[in_idx], effective_n_src)
            ASSIGN_INDEX(dest);
#if HAS_FUSED_OPS
            FUSED_OPS;
            output[out_idx] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
#else
            output[out_idx] = ACTIVATION(val, ACTIVATION_PARAMS);
#endif
        }
    } else {
        // Chunked path: process source slices in chunks of ROW_REDUCE_LOCAL_CAP.
        for (uint c_base = 0u; c_base < cols; c_base += lws) {
            const uint c = c_base + lid;
            const bool active = (c < cols);

            DECLARE_COORDS
            uint out_idx = 0u;
            uint in_idx = 0u;
            bool in_update_bounds = false;
            if (active) {
                DECODE_SLICE_COORDS(c)
                out_idx = GET_OUTPUT_INDEX(ORDER);
                in_idx = GET_INPUT_INDEX(ORDER);
                in_update_bounds = IN_UPDATE_BOUNDS;
            }

            int total_src = 0;
            ROW_REDUCE_DECL_AND_INIT_ACC(active && in_update_bounds && USE_INIT_VAL, data[in_idx])

            for (uint r_base = 0u; r_base < src_axis_size; r_base += (uint)ROW_REDUCE_LOCAL_CAP) {
                const uint r_end = min(r_base + (uint)ROW_REDUCE_LOCAL_CAP, src_axis_size);
                int n_chunk;
                SCAN_MATCHING_ROWS(r_base, r_end, n_chunk)
                barrier(CLK_LOCAL_MEM_FENCE);

                total_src += n_chunk;
                if (active && in_update_bounds && n_chunk > 0) {
                    for (int k = 0; k < n_chunk; ++k) {
                        const uint r = (uint)src_rows[k];
                        ASSIGN_INDEX(r);
                        const INPUT0_TYPE upd = updates[GET_UPDATES_INDEX(ORDER)];
                        ROW_REDUCE_ACCUMULATE(upd)
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }

            if (active) {
                const int effective_n_src = in_update_bounds ? total_src : 0;
                INPUT0_TYPE val;
                ROW_REDUCE_FINALIZE(val, data[in_idx], effective_n_src)
                ASSIGN_INDEX(dest);
#if HAS_FUSED_OPS
                FUSED_OPS;
                output[out_idx] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
#else
                output[out_idx] = ACTIVATION(val, ACTIVATION_PARAMS);
#endif
            }
        }
    }
}

#undef GET_INPUT_INDEX
#undef GET_INDICES_INDEX
#undef GET_UPDATES_INDEX
#undef GET_OUTPUT_INDEX
#undef ORDER
#undef SCAN_ORDER
#undef DECLARE_COORDS
#undef DECLARE_SCAN_COORDS
#undef ASSIGN_INDEX
#undef ASSIGN_SCAN_INDEX
#undef AXIS_SIZE
#undef SRC_AXIS_SIZE
#undef DECODE_X
#undef CHECK_X_BOUNDS
#undef DECODE_Y
#undef CHECK_Y_BOUNDS
#undef DECODE_Z
#undef CHECK_Z_BOUNDS
#undef DECODE_W
#undef CHECK_W_BOUNDS
#undef DECODE_F
#undef CHECK_F_BOUNDS
#undef DECODE_B
#undef CHECK_B_BOUNDS
#undef DECODE_SLICE_COORDS
#undef IN_UPDATE_BOUNDS
#undef ROW_REDUCE_DECL_AND_INIT_ACC
#undef ROW_REDUCE_ACCUMULATE
#undef ROW_REDUCE_FINALIZE
#undef SCAN_MATCHING_ROWS
#undef SUM_MODE
#undef PROD_MODE
#undef MIN_MODE
#undef MAX_MODE
#undef MEAN_MODE
#undef FP_SCALE
#undef FP_SCALE_MAX
#undef FP_SCALE_MIN
