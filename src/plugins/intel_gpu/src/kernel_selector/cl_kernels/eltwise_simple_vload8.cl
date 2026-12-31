// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

#if !IS_DYNAMIC_VLOAD8

KERNEL(eltwise_gpu_vload8)(INPUTS_DECLS
                           __global OUTPUT_TYPE* output)
{
    const uint global_id = get_global_id(0);

    VLOAD_DECLS

    MAKE_VECTOR_TYPE(OUTPUT_COMPUTE_TYPE, 8) res;

    DO_ELTWISE

    MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out = TO_OUTPUT_VECTOR_TYPE(ACTIVATION(res, ACTIVATION_PARAMS), 8);

    vstore8(out, global_id, output);

}

#else

#define TO_TYPE(type, val) CAT(convert_, type)(val)
#define BCAST_COORD(coord, dim) ((dim) == 1 ? (size_t)0 : (size_t)(coord))

#define GET_DATA_INDEX_4D_64(prefix, b, f, y, x) \
    ((size_t)CAT(prefix, _OFFSET) + \
     (size_t)(x) * (size_t)CAT(prefix, _X_PITCH) + \
     (size_t)(y) * (size_t)CAT(prefix, _Y_PITCH) + \
     (size_t)(f) * (size_t)CAT(prefix, _FEATURE_PITCH) + \
     (size_t)(b) * (size_t)CAT(prefix, _BATCH_PITCH))

#define GET_DATA_INDEX_5D_64(prefix, b, f, z, y, x) \
    ((size_t)CAT(prefix, _OFFSET) + \
     (size_t)(x) * (size_t)CAT(prefix, _X_PITCH) + \
     (size_t)(y) * (size_t)CAT(prefix, _Y_PITCH) + \
     (size_t)(z) * (size_t)CAT(prefix, _Z_PITCH) + \
     (size_t)(f) * (size_t)CAT(prefix, _FEATURE_PITCH) + \
     (size_t)(b) * (size_t)CAT(prefix, _BATCH_PITCH))

#define GET_BCAST_INDEX_4D_64(prefix, b, f, y, x) \
    ((size_t)CAT(prefix, _OFFSET) + \
     BCAST_COORD(x, CAT(prefix, _SIZE_X)) * (size_t)CAT(prefix, _X_PITCH) + \
     BCAST_COORD(y, CAT(prefix, _SIZE_Y)) * (size_t)CAT(prefix, _Y_PITCH) + \
     BCAST_COORD(f, CAT(prefix, _FEATURE_NUM)) * (size_t)CAT(prefix, _FEATURE_PITCH) + \
     BCAST_COORD(b, CAT(prefix, _BATCH_NUM)) * (size_t)CAT(prefix, _BATCH_PITCH))

#define GET_BCAST_INDEX_5D_64(prefix, b, f, z, y, x) \
    ((size_t)CAT(prefix, _OFFSET) + \
     BCAST_COORD(x, CAT(prefix, _SIZE_X)) * (size_t)CAT(prefix, _X_PITCH) + \
     BCAST_COORD(y, CAT(prefix, _SIZE_Y)) * (size_t)CAT(prefix, _Y_PITCH) + \
     BCAST_COORD(z, CAT(prefix, _SIZE_Z)) * (size_t)CAT(prefix, _Z_PITCH) + \
     BCAST_COORD(f, CAT(prefix, _FEATURE_NUM)) * (size_t)CAT(prefix, _FEATURE_PITCH) + \
     BCAST_COORD(b, CAT(prefix, _BATCH_NUM)) * (size_t)CAT(prefix, _BATCH_PITCH))

KERNEL(eltwise_gpu_vload8)(
    OPTIONAL_SHAPE_INFO_ARG
    INPUTS_DECLS
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
#if IS_DYNAMIC_CROP
    , int runtime_offset
#endif
)
{
    const uint vec_axis = (VLOAD8_CAN_USE_B_AXIS) ? 3u :
                          (VLOAD8_CAN_USE_F_AXIS) ? 2u :
                          (VLOAD8_CAN_USE_Y_AXIS) ? 1u : 0u;

    size_t b = 0;
    size_t f = 0;
#if OUTPUT_DIMS == 5
    size_t z = 0;
#endif
    size_t y = 0;
    size_t x = 0;
    size_t inner_idx = 0;
    size_t inner_dim = 0;
    size_t b_lane_step = 0;
    size_t f_lane_step = 0;
    size_t y_lane_step = 0;
    size_t x_lane_step = 0;

    if (vec_axis == 3u) {
        b = (size_t)get_global_id(0) * 8;
        inner_idx = b;
        inner_dim = (size_t)OUTPUT_BATCH_NUM;
        b_lane_step = 1;
    } else if (vec_axis == 2u) {
        f = (size_t)get_global_id(0) * 8;
        b = (size_t)get_global_id(1);
        inner_idx = f;
        inner_dim = (size_t)OUTPUT_FEATURE_NUM;
        f_lane_step = 1;
    } else if (vec_axis == 1u) {
        y = (size_t)get_global_id(0) * 8;
#if OUTPUT_DIMS == 5
        z = (size_t)get_global_id(1);
        const size_t bf = (size_t)get_global_id(2);
        f = bf % (size_t)OUTPUT_FEATURE_NUM;
        b = bf / (size_t)OUTPUT_FEATURE_NUM;
#else
        f = (size_t)get_global_id(1);
        b = (size_t)get_global_id(2);
#endif
        inner_idx = y;
        inner_dim = (size_t)OUTPUT_SIZE_Y;
        y_lane_step = 1;
    } else {
        x = (size_t)get_global_id(0) * 8;
#if OUTPUT_DIMS == 5
        const size_t yz = (size_t)get_global_id(1);
        y = yz % (size_t)OUTPUT_SIZE_Y;
        z = yz / (size_t)OUTPUT_SIZE_Y;
        const size_t bf = (size_t)get_global_id(2);
        f = bf % (size_t)OUTPUT_FEATURE_NUM;
        b = bf / (size_t)OUTPUT_FEATURE_NUM;
#else
        y = (size_t)get_global_id(1);
        const size_t bf = (size_t)get_global_id(2);
        f = bf % (size_t)OUTPUT_FEATURE_NUM;
        b = bf / (size_t)OUTPUT_FEATURE_NUM;
#endif
        inner_idx = x;
        inner_dim = (size_t)OUTPUT_SIZE_X;
        x_lane_step = 1;
    }

    if (inner_idx >= inner_dim) {
        return;
    }

#if OUTPUT_DIMS == 5
    const size_t out_off = GET_DATA_INDEX_5D_64(OUTPUT, b, f, z, y, x);
#else
    const size_t out_off = GET_DATA_INDEX_4D_64(OUTPUT, b, f, y, x);
#endif

    VLOAD_OFFSET_DECLS

#if HAS_INNER_TAIL
    if (inner_idx + 8 <= inner_dim) {
#endif
        VLOAD_DECLS

        MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) res;
        DO_ELTWISE

        MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out;
#if HAS_FUSED_OPS
    #if CAN_USE_FUSED_VEC
        if (FUSED_VEC_RUNTIME_COND) {
            FUSED_OPS_VEC;
            out = FUSED_OPS_RESULT_VEC;
        } else
    #endif
        {
            unroll_for (uint lane = 0; lane < 8; ++lane) {
                const size_t sc_b = b + b_lane_step * lane;
                const size_t sc_f = f + f_lane_step * lane;
    #if OUTPUT_DIMS == 5
                const size_t sc_z = z;
    #endif
                const size_t sc_y = y + y_lane_step * lane;
                const size_t sc_x = x + x_lane_step * lane;
                ACCUMULATOR_TYPE res_s = res[lane];
                FUSED_OPS_SCALAR;
                out[lane] = FUSED_OPS_RESULT_SCALAR;
            }
        }
#else
        out = TO_OUTPUT_VECTOR_TYPE(ACTIVATION_TYPED(res, ACTIVATION_PARAMS_TYPED), 8);
#endif
        vstore8(out, 0, output + out_off);
#if HAS_INNER_TAIL
    } else {
        const uint rem = (uint)(inner_dim - inner_idx);
        for (uint lane = 0; lane < rem; ++lane) {
            const size_t sc_b = b + b_lane_step * lane;
            const size_t sc_f = f + f_lane_step * lane;
#if OUTPUT_DIMS == 5
            const size_t sc_z = z;
#endif
            const size_t sc_y = y + y_lane_step * lane;
            const size_t sc_x = x + x_lane_step * lane;

            SCALAR_LOAD_DECLS

            ACCUMULATOR_TYPE res_s;
            DO_ELTWISE_SCALAR

#if HAS_FUSED_OPS
            FUSED_OPS_SCALAR;
            output[out_off + (size_t)lane] = FUSED_OPS_RESULT_SCALAR;
#else
            output[out_off + (size_t)lane] = TO_OUTPUT_TYPE(ACTIVATION_TYPED(res_s, ACTIVATION_PARAMS_TYPED));
#endif
        }
    }
#endif
}

#undef TO_TYPE
#undef BCAST_COORD
#undef GET_DATA_INDEX_4D_64
#undef GET_DATA_INDEX_5D_64
#undef GET_BCAST_INDEX_4D_64
#undef GET_BCAST_INDEX_5D_64

#endif
