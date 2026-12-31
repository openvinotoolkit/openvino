// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

// Per (b, f): input spatial index s = r * MATRIX_COLS + c is written to output spatial index c * MATRIX_ROWS + r.
// gws: (cols aligned to TILE, row tiles * TILE / ROWS_PER_ITEM, batch * feature splits); lws: (TILE, TILE / ROWS_PER_ITEM, 1).

#define STEP (TILE / ROWS_PER_ITEM)
#define FEATURE_SPLITS ((INPUT0_FEATURE_NUM + FEATURES_PER_GROUP - 1) / FEATURES_PER_GROUP)

__attribute__((reqd_work_group_size(TILE, STEP, 1)))
KERNEL(permute_spatial_rotate)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
) {
    __local INPUT0_TYPE tile[TILE][TILE + 1];

    const uint lx = get_local_id(0);
    const uint ly = get_local_id(1);
    const uint col_base = get_group_id(0) * TILE;
    const uint row_base = get_group_id(1) * TILE;
    const uint b = get_global_id(2) / FEATURE_SPLITS;
    const uint f_begin = (get_global_id(2) % FEATURE_SPLITS) * FEATURES_PER_GROUP;
    const uint f_end = min(f_begin + FEATURES_PER_GROUP, (uint)INPUT0_FEATURE_NUM);

    for (uint f = f_begin; f < f_end; ++f) {
        unroll_for (uint i = 0; i < ROWS_PER_ITEM; ++i) {
            const uint r = row_base + ly + i * STEP;
            const uint c = col_base + lx;
            if (r < MATRIX_ROWS && c < MATRIX_COLS) {
                const uint s = r * MATRIX_COLS + c;
                const uint x = s % INPUT0_SIZE_X;
                const uint y = (s / INPUT0_SIZE_X) % INPUT0_SIZE_Y;
                const uint z = s / (INPUT0_SIZE_X * INPUT0_SIZE_Y);
                tile[ly + i * STEP][lx] = input[INPUT0_GET_INDEX(b, f, z, y, x)];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        unroll_for (uint i = 0; i < ROWS_PER_ITEM; ++i) {
            const uint c = col_base + ly + i * STEP;
            const uint r = row_base + lx;
            if (r < MATRIX_ROWS && c < MATRIX_COLS) {
                const uint s = c * MATRIX_ROWS + r;
                const uint ox = s % OUTPUT_SIZE_X;
                const uint oy = (s / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y;
                const uint oz = s / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
                const INPUT0_TYPE input_var = tile[lx][ly + i * STEP];
#if HAS_FUSED_OPS
                FUSED_OPS;
                output[OUTPUT_GET_INDEX(b, f, oz, oy, ox)] = FUSED_OPS_RESULT;
#else
                output[OUTPUT_GET_INDEX(b, f, oz, oy, ox)] = TO_OUTPUT_TYPE(ACTIVATION(input_var, ACTIVATION_PARAMS));
#endif
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

#undef STEP
#undef FEATURE_SPLITS
