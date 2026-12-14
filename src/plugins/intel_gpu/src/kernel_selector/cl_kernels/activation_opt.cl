// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"

#if !IS_DYNAMIC_OPT

KERNEL(activation)(
    __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
    )
{
    const unsigned int x = (uint)get_global_id(0) * NUM_COLS_WI;
    unsigned int input_offset  = x + INPUT0_OFFSET;
    unsigned int output_offset = x + OUTPUT_OFFSET;

    typedef CAT(INPUT0_TYPE, 4) input_t;
	typedef CAT(INPUT0_COMPUTE_TYPE, 4) input_compute_t;
    typedef CAT(OUTPUT_TYPE, 4) output_t;

    input_t v = ((__global input_t*) (input + input_offset))[0];

    input_compute_t v_compute = ACTIVATION_KERNEL(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(v, 4), ACTIVATION_PARAMS_KERNEL);

#if HAS_FUSED_OPS
    output_t result;
	v = TO_INPUT0_VECTOR_TYPE(v_compute, 4);
    #if !CAN_USE_VECTOR
        for (int i = 0; i < 4; i++) {
            FUSED_OPS_SCALAR;
            result[i] = FUSED_OPS_RESULT_SCALAR;
        }
    #else
        FUSED_OPS_VECTOR;
        result = FUSED_OPS_RESULT_VECTOR;
    #endif
    *((__global output_t*)(output + output_offset)) = result;
#else
    *((__global output_t*)(output + output_offset)) = TO_OUTPUT_VECTOR_TYPE(v_compute, 4);
#endif
}

#else

#define VLOAD_N(off, ptr) CAT(vload, VEC_SIZE)(off, ptr)
#define VSTORE_N(val, off, ptr) CAT(vstore, VEC_SIZE)(val, off, ptr)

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

#if USE_SUBGROUP_BLOCK_IO
REQD_SUB_GROUP_SIZE(16)
#endif
KERNEL(activation)(
    OPTIONAL_SHAPE_INFO_ARG
    __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
    )
{
    const uint vec_axis = (ACT_CAN_USE_B_AXIS) ? 4u :
                          (ACT_CAN_USE_F_AXIS) ? 3u :
#if OUTPUT_DIMS == 5
                          (ACT_CAN_USE_Z_AXIS) ? 2u :
#endif
                          (ACT_CAN_USE_Y_AXIS) ? 1u : 0u;

#if USE_SUBGROUP_BLOCK_IO
    const uint sglid = get_sub_group_local_id();
    const size_t sg_gid0 = (size_t)get_global_id(0) - (size_t)sglid;
    const size_t sg_inner_base = sg_gid0 * (size_t)VEC_SIZE;

    size_t b = 0;
    size_t f = 0;
#if OUTPUT_DIMS == 5
    size_t z = 0;
#endif
    size_t y = 0;
    size_t x = 0;
    size_t inner_dim = 0;

    if (vec_axis == 4u) {
        b = sg_inner_base;
        inner_dim = (size_t)OUTPUT_BATCH_NUM;
    } else if (vec_axis == 3u) {
        f = sg_inner_base;
        b = (size_t)get_global_id(1);
        inner_dim = (size_t)OUTPUT_FEATURE_NUM;
#if OUTPUT_DIMS == 5
    } else if (vec_axis == 2u) {
        z = sg_inner_base;
        f = (size_t)get_global_id(1);
        b = (size_t)get_global_id(2);
        inner_dim = (size_t)OUTPUT_SIZE_Z;
#endif
    } else if (vec_axis == 1u) {
        y = sg_inner_base;
#if OUTPUT_DIMS == 5
        z = (size_t)get_global_id(1);
        const size_t bf = (size_t)get_global_id(2);
        f = bf % (size_t)OUTPUT_FEATURE_NUM;
        b = bf / (size_t)OUTPUT_FEATURE_NUM;
#else
        f = (size_t)get_global_id(1);
        b = (size_t)get_global_id(2);
#endif
        inner_dim = (size_t)OUTPUT_SIZE_Y;
    } else {
        x = sg_inner_base;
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
        inner_dim = (size_t)OUTPUT_SIZE_X;
    }

    if (sg_inner_base >= inner_dim) {
        return;
    }

#if OUTPUT_DIMS == 5
    const size_t sg_in_off = GET_DATA_INDEX_5D_64(INPUT0, b, f, z, y, x);
    const size_t sg_out_off = GET_DATA_INDEX_5D_64(OUTPUT, b, f, z, y, x);
#else
    const size_t sg_in_off = GET_DATA_INDEX_4D_64(INPUT0, b, f, y, x);
    const size_t sg_out_off = GET_DATA_INDEX_4D_64(OUTPUT, b, f, y, x);
#endif

    typedef MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE) input_vec_t;
    typedef MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, VEC_SIZE) input_compute_vec_t;
    typedef MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) output_vec_t;

    const size_t sg_block_elems = (size_t)(16u * VEC_SIZE);
#if HAS_INNER_TAIL
    if (inner_dim >= sg_block_elems && sg_inner_base + sg_block_elems <= inner_dim) {
#endif
        input_vec_t v_raw;
        const bool in_block_aligned = (((uintptr_t)(input + sg_in_off) & (uintptr_t)0xFu) == (uintptr_t)0u);
        const bool out_block_aligned = (((uintptr_t)(output + sg_out_off) & (uintptr_t)0xFu) == (uintptr_t)0u);
        if (in_block_aligned) {
            v_raw = CAT(DT_INPUT_BLOCK_READ, VEC_SIZE)(input, sg_in_off);
        } else {
            unroll_for (uint k = 0; k < VEC_SIZE; ++k) {
                v_raw[k] = input[sg_in_off + (size_t)(k * 16u + sglid)];
            }
        }

        const input_compute_vec_t v_in = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(v_raw, VEC_SIZE);
        const input_compute_vec_t v_compute = ACTIVATION_KERNEL(v_in, ACTIVATION_PARAMS_KERNEL);
        output_vec_t res_out = TO_OUTPUT_VECTOR_TYPE(v_compute, VEC_SIZE);

        if (out_block_aligned) {
            CAT(DT_OUTPUT_BLOCK_WRITE, VEC_SIZE)(output, sg_out_off, res_out);
        } else {
            unroll_for (uint k = 0; k < VEC_SIZE; ++k) {
                output[sg_out_off + (size_t)(k * 16u + sglid)] = res_out[k];
            }
        }
#if HAS_INNER_TAIL
    } else {
        const size_t rem = inner_dim - sg_inner_base;
        const size_t chunk_elems = rem < sg_block_elems ? rem : sg_block_elems;
        for (size_t off = (size_t)sglid; off < chunk_elems; off += 16u) {
            const INPUT0_COMPUTE_TYPE v_in_s = DECODE_INPUT0_COMPUTE_TYPE(input[sg_in_off + off]);
            const INPUT0_COMPUTE_TYPE v_compute_s = ACTIVATION_KERNEL(v_in_s, ACTIVATION_PARAMS_KERNEL);
            output[sg_out_off + off] = TO_OUTPUT_TYPE(v_compute_s);
        }
    }
#endif
#else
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
#if OUTPUT_DIMS == 5
    size_t z_lane_step = 0;
#endif
    size_t y_lane_step = 0;
    size_t x_lane_step = 0;

    if (vec_axis == 4u) {
        b = (size_t)get_global_id(0) * VEC_SIZE;
        inner_idx = b;
        inner_dim = (size_t)OUTPUT_BATCH_NUM;
        b_lane_step = 1;
    } else if (vec_axis == 3u) {
        f = (size_t)get_global_id(0) * VEC_SIZE;
        b = (size_t)get_global_id(1);
        inner_idx = f;
        inner_dim = (size_t)OUTPUT_FEATURE_NUM;
        f_lane_step = 1;
#if OUTPUT_DIMS == 5
    } else if (vec_axis == 2u) {
        z = (size_t)get_global_id(0) * VEC_SIZE;
        f = (size_t)get_global_id(1);
        b = (size_t)get_global_id(2);
        inner_idx = z;
        inner_dim = (size_t)OUTPUT_SIZE_Z;
        z_lane_step = 1;
#endif
    } else if (vec_axis == 1u) {
        y = (size_t)get_global_id(0) * VEC_SIZE;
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
        x = (size_t)get_global_id(0) * VEC_SIZE;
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
    const size_t in_off = GET_DATA_INDEX_5D_64(INPUT0, b, f, z, y, x);
    const size_t out_off = GET_DATA_INDEX_5D_64(OUTPUT, b, f, z, y, x);
#else
    const size_t in_off = GET_DATA_INDEX_4D_64(INPUT0, b, f, y, x);
    const size_t out_off = GET_DATA_INDEX_4D_64(OUTPUT, b, f, y, x);
#endif

    typedef MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE) input_vec_t;
    typedef MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, VEC_SIZE) input_compute_vec_t;
    typedef MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) output_vec_t;

#if HAS_INNER_TAIL
    if (inner_idx + VEC_SIZE <= inner_dim) {
#endif
        const input_vec_t v_raw = VLOAD_N(0, input + in_off);
        const input_compute_vec_t v_in = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(v_raw, VEC_SIZE);
        const input_compute_vec_t v_compute = ACTIVATION_KERNEL(v_in, ACTIVATION_PARAMS_KERNEL);

#if HAS_FUSED_OPS
        output_vec_t out;
        input_vec_t v = TO_INPUT0_VECTOR_TYPE(v_compute, VEC_SIZE);
    #if CAN_USE_FUSED_VEC
        if (FUSED_VEC_RUNTIME_COND) {
            FUSED_OPS_VEC;
            out = FUSED_OPS_RESULT_VEC;
        } else
    #endif
        {
            unroll_for (uint lane = 0; lane < VEC_SIZE; ++lane) {
                const size_t sc_b = b + b_lane_step * lane;
                const size_t sc_f = f + f_lane_step * lane;
    #if OUTPUT_DIMS == 5
                const size_t sc_z = z + z_lane_step * lane;
    #endif
                const size_t sc_y = y + y_lane_step * lane;
                const size_t sc_x = x + x_lane_step * lane;
                INPUT0_TYPE v_s = v[lane];
                FUSED_OPS_SCALAR;
                out[lane] = FUSED_OPS_RESULT_SCALAR;
            }
        }
        VSTORE_N(out, 0, output + out_off);
#else
        VSTORE_N(TO_OUTPUT_VECTOR_TYPE(v_compute, VEC_SIZE), 0, output + out_off);
#endif
#if HAS_INNER_TAIL
    } else {
        const uint rem = (uint)(inner_dim - inner_idx);
        for (uint lane = 0; lane < rem; ++lane) {
            const INPUT0_COMPUTE_TYPE v_in_s = DECODE_INPUT0_COMPUTE_TYPE(input[in_off + (size_t)lane]);
            const INPUT0_COMPUTE_TYPE v_compute_s = ACTIVATION_KERNEL(v_in_s, ACTIVATION_PARAMS_KERNEL);
#if HAS_FUSED_OPS
            const size_t sc_b = b + b_lane_step * lane;
            const size_t sc_f = f + f_lane_step * lane;
#if OUTPUT_DIMS == 5
            const size_t sc_z = z + z_lane_step * lane;
#endif
            const size_t sc_y = y + y_lane_step * lane;
            const size_t sc_x = x + x_lane_step * lane;
            INPUT0_TYPE v_s = TO_INPUT0_TYPE(v_compute_s);
            FUSED_OPS_SCALAR;
            output[out_off + (size_t)lane] = FUSED_OPS_RESULT_SCALAR;
#else
            output[out_off + (size_t)lane] = TO_OUTPUT_TYPE(v_compute_s);
#endif
        }
    }
#endif
#endif
}

#undef VLOAD_N
#undef VSTORE_N
#undef GET_DATA_INDEX_4D_64
#undef GET_DATA_INDEX_5D_64

#endif
