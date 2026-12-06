// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/fetch_utils.cl"

#ifdef CONCAT_VEC_OPT
#if OUTPUT_DIMS <= 4
#   define CONCAT_GET_OFFSET(prefix, b, f, w, z, y, x) \
        ((ulong)CAT(prefix, _GET_INDEX)((ulong)(b), (ulong)(f), (ulong)(y), (ulong)(x)))
#elif OUTPUT_DIMS == 5
#   define CONCAT_GET_OFFSET(prefix, b, f, w, z, y, x) \
        ((ulong)CAT(prefix, _GET_INDEX)((ulong)(b), (ulong)(f), (ulong)(z), (ulong)(y), (ulong)(x)))
#elif OUTPUT_DIMS == 6
#   define CONCAT_GET_OFFSET(prefix, b, f, w, z, y, x) \
        ((ulong)CAT(prefix, _GET_INDEX)((ulong)(b), (ulong)(f), (ulong)(w), (ulong)(z), (ulong)(y), (ulong)(x)))
#else
#   error concatenation_gpu_simple_ref.cl: Unsupported OUTPUT_DIMS in CONCAT_VEC_OPT.
#endif

#if CONCAT_MULTI_INPUT
#if CONCAT_X
#   define CONCAT_DIM_SIZE(prefix) ((uint)CAT(prefix, _SIZE_X))
#elif CONCAT_Y
#   define CONCAT_DIM_SIZE(prefix) ((uint)CAT(prefix, _SIZE_Y))
#elif CONCAT_Z
#   define CONCAT_DIM_SIZE(prefix) ((uint)CAT(prefix, _SIZE_Z))
#elif CONCAT_W
#   define CONCAT_DIM_SIZE(prefix) ((uint)CAT(prefix, _SIZE_W))
#elif CONCAT_FEATURE
#   define CONCAT_DIM_SIZE(prefix) ((uint)CAT(prefix, _FEATURE_NUM))
#elif CONCAT_BATCH
#   define CONCAT_DIM_SIZE(prefix) ((uint)CAT(prefix, _BATCH_NUM))
#else
#   error concatenation_gpu_simple_ref.cl: Unrecognized concat axis.
#endif

KERNEL (concatenation_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input0,
    const __global INPUT1_TYPE* input1,
#if CONCAT_INPUTS_COUNT >= 3
    const __global INPUT2_TYPE* input2,
#endif
#if CONCAT_INPUTS_COUNT >= 4
    const __global INPUT3_TYPE* input3,
#endif
    __global OUTPUT_TYPE* output
)
{
    const ulong linear_id = (ulong)get_global_id(0);
#if VEC_AXIS_X
    const ulong vec_blocks = (ulong)OUTPUT_SIZE_X / VEC_SIZE;
    const ulong total_spatial = (ulong)OUTPUT_SIZE_Y * (ulong)OUTPUT_SIZE_Z * (ulong)OUTPUT_SIZE_W;
#else
    const ulong vec_blocks = (ulong)OUTPUT_SIZE_Y / VEC_SIZE;
    const ulong total_spatial = (ulong)OUTPUT_SIZE_Z * (ulong)OUTPUT_SIZE_W;
#endif
    const ulong total_vec_blocks = (ulong)OUTPUT_BATCH_NUM * (ulong)OUTPUT_FEATURE_NUM * total_spatial * vec_blocks;
    if (linear_id >= total_vec_blocks) {
        return;
    }

    uint out_x = 0;
    uint out_y = 0;
    uint out_z = 0;
    uint out_w = 0;
    uint out_f = 0;
    uint out_b = 0;

    if (total_vec_blocks <= (ulong)0xffffffffu) {
        const uint lid32 = (uint)linear_id;
        const uint vb32 = (uint)vec_blocks;
#if VEC_AXIS_X
        out_x = (lid32 % vb32) * VEC_SIZE;
        uint rem = lid32 / vb32;
        out_y = rem % (uint)OUTPUT_SIZE_Y;
        rem /= (uint)OUTPUT_SIZE_Y;
#else
        out_y = (lid32 % vb32) * VEC_SIZE;
        uint rem = lid32 / vb32;
#endif
#if OUTPUT_DIMS == 5
        out_z = rem % (uint)OUTPUT_SIZE_Z;
        rem /= (uint)OUTPUT_SIZE_Z;
#elif OUTPUT_DIMS == 6
        out_z = rem % (uint)OUTPUT_SIZE_Z;
        rem /= (uint)OUTPUT_SIZE_Z;
        out_w = rem % (uint)OUTPUT_SIZE_W;
        rem /= (uint)OUTPUT_SIZE_W;
#endif
        out_f = rem % (uint)OUTPUT_FEATURE_NUM;
        out_b = rem / (uint)OUTPUT_FEATURE_NUM;
    } else {
#if VEC_AXIS_X
        out_x = (uint)(linear_id % vec_blocks) * VEC_SIZE;
        ulong rem = linear_id / vec_blocks;
        out_y = (uint)(rem % (ulong)OUTPUT_SIZE_Y);
        rem /= (ulong)OUTPUT_SIZE_Y;
#else
        out_y = (uint)(linear_id % vec_blocks) * VEC_SIZE;
        ulong rem = linear_id / vec_blocks;
#endif
#if OUTPUT_DIMS == 5
        out_z = (uint)(rem % (ulong)OUTPUT_SIZE_Z);
        rem /= (ulong)OUTPUT_SIZE_Z;
#elif OUTPUT_DIMS == 6
        out_z = (uint)(rem % (ulong)OUTPUT_SIZE_Z);
        rem /= (ulong)OUTPUT_SIZE_Z;
        out_w = (uint)(rem % (ulong)OUTPUT_SIZE_W);
        rem /= (ulong)OUTPUT_SIZE_W;
#endif
        out_f = (uint)(rem % (ulong)OUTPUT_FEATURE_NUM);
        out_b = (uint)(rem / (ulong)OUTPUT_FEATURE_NUM);
    }

    uint in_x = out_x;
    uint in_y = out_y;
    uint in_z = out_z;
    uint in_w = out_w;
    uint in_f = out_f;
    uint in_b = out_b;

#if CONCAT_X
    const uint out_c = out_x;
#elif CONCAT_Y
    const uint out_c = out_y;
#elif CONCAT_Z
    const uint out_c = out_z;
#elif CONCAT_W
    const uint out_c = out_w;
#elif CONCAT_FEATURE
    const uint out_c = out_f;
#elif CONCAT_BATCH
    const uint out_c = out_b;
#endif

    const uint c0 = CONCAT_DIM_SIZE(INPUT0);
#if CONCAT_INPUTS_COUNT >= 3
    const uint c1 = c0 + CONCAT_DIM_SIZE(INPUT1);
#endif
#if CONCAT_INPUTS_COUNT >= 4
    const uint c2 = c1 + CONCAT_DIM_SIZE(INPUT2);
#endif

    uint in_c = out_c;
    uint src_idx = 0;
    if (out_c < c0) {
        in_c = out_c;
        src_idx = 0;
    }
#if CONCAT_INPUTS_COUNT == 2
    else {
        in_c = out_c - c0;
        src_idx = 1;
    }
#elif CONCAT_INPUTS_COUNT == 3
    else if (out_c < c1) {
        in_c = out_c - c0;
        src_idx = 1;
    } else {
        in_c = out_c - c1;
        src_idx = 2;
    }
#elif CONCAT_INPUTS_COUNT == 4
    else if (out_c < c1) {
        in_c = out_c - c0;
        src_idx = 1;
    } else if (out_c < c2) {
        in_c = out_c - c1;
        src_idx = 2;
    } else {
        in_c = out_c - c2;
        src_idx = 3;
    }
#endif

#if CONCAT_X
    in_x = in_c;
#elif CONCAT_Y
    in_y = in_c;
#elif CONCAT_Z
    in_z = in_c;
#elif CONCAT_W
    in_w = in_c;
#elif CONCAT_FEATURE
    in_f = in_c;
#elif CONCAT_BATCH
    in_b = in_c;
#endif

    MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) in_vec;
    if (src_idx == 0) {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT0, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input0 + (size_t)input_offset);
    }
#if CONCAT_INPUTS_COUNT == 2
    else {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT1, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input1 + (size_t)input_offset);
    }
#elif CONCAT_INPUTS_COUNT == 3
    else if (src_idx == 1) {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT1, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input1 + (size_t)input_offset);
    } else {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT2, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input2 + (size_t)input_offset);
    }
#elif CONCAT_INPUTS_COUNT == 4
    else if (src_idx == 1) {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT1, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input1 + (size_t)input_offset);
    } else if (src_idx == 2) {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT2, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input2 + (size_t)input_offset);
    } else {
        const ulong input_offset = CONCAT_GET_OFFSET(INPUT3, in_b, in_f, in_w, in_z, in_y, in_x);
        in_vec = CAT(vload, VEC_SIZE)(0, input3 + (size_t)input_offset);
    }
#endif

    const ulong output_offset = CONCAT_GET_OFFSET(OUTPUT, out_b, out_f, out_w, out_z, out_y, out_x);
    CAT(vstore, VEC_SIZE)(in_vec, 0, output + (size_t)output_offset);
}

#undef CONCAT_DIM_SIZE
#else // CONCAT_MULTI_INPUT
KERNEL (concatenation_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    uint output_offset_in_concat_axis
)
{
    const ulong linear_id = (ulong)get_global_id(0);
#if VEC_AXIS_X
    const ulong vec_blocks = (ulong)INPUT0_SIZE_X / VEC_SIZE;
    const ulong total_spatial = (ulong)INPUT0_SIZE_Y * (ulong)INPUT0_SIZE_Z * (ulong)INPUT0_SIZE_W;
#else
    const ulong vec_blocks = (ulong)INPUT0_SIZE_Y / VEC_SIZE;
    const ulong total_spatial = (ulong)INPUT0_SIZE_Z * (ulong)INPUT0_SIZE_W;
#endif
    const ulong total_vec_blocks = (ulong)INPUT0_BATCH_NUM * (ulong)INPUT0_FEATURE_NUM * total_spatial * vec_blocks;
    if (linear_id >= total_vec_blocks) {
        return;
    }

    uint x = 0;
    uint y = 0;
    uint z = 0;
    uint w = 0;
    uint f = 0;
    uint b = 0;

    if (total_vec_blocks <= (ulong)0xffffffffu) {
        const uint lid32 = (uint)linear_id;
        const uint vb32 = (uint)vec_blocks;
#if VEC_AXIS_X
        x = (lid32 % vb32) * VEC_SIZE;
        uint rem = lid32 / vb32;
        y = rem % (uint)INPUT0_SIZE_Y;
        rem /= (uint)INPUT0_SIZE_Y;
#else
        y = (lid32 % vb32) * VEC_SIZE;
        uint rem = lid32 / vb32;
#endif
#if OUTPUT_DIMS == 5
        z = rem % (uint)INPUT0_SIZE_Z;
        rem /= (uint)INPUT0_SIZE_Z;
#elif OUTPUT_DIMS == 6
        z = rem % (uint)INPUT0_SIZE_Z;
        rem /= (uint)INPUT0_SIZE_Z;
        w = rem % (uint)INPUT0_SIZE_W;
        rem /= (uint)INPUT0_SIZE_W;
#endif
        f = rem % (uint)INPUT0_FEATURE_NUM;
        b = rem / (uint)INPUT0_FEATURE_NUM;
    } else {
#if VEC_AXIS_X
        x = (uint)(linear_id % vec_blocks) * VEC_SIZE;
        ulong rem = linear_id / vec_blocks;
        y = (uint)(rem % (ulong)INPUT0_SIZE_Y);
        rem /= (ulong)INPUT0_SIZE_Y;
#else
        y = (uint)(linear_id % vec_blocks) * VEC_SIZE;
        ulong rem = linear_id / vec_blocks;
#endif
#if OUTPUT_DIMS == 5
        z = (uint)(rem % (ulong)INPUT0_SIZE_Z);
        rem /= (ulong)INPUT0_SIZE_Z;
#elif OUTPUT_DIMS == 6
        z = (uint)(rem % (ulong)INPUT0_SIZE_Z);
        rem /= (ulong)INPUT0_SIZE_Z;
        w = (uint)(rem % (ulong)INPUT0_SIZE_W);
        rem /= (ulong)INPUT0_SIZE_W;
#endif
        f = (uint)(rem % (ulong)INPUT0_FEATURE_NUM);
        b = (uint)(rem / (ulong)INPUT0_FEATURE_NUM);
    }

    uint out_x = x;
    uint out_y = y;
    uint out_z = z;
    uint out_w = w;
    uint out_f = f;
    uint out_b = b;

#if CONCAT_X
    out_x += output_offset_in_concat_axis;
#elif CONCAT_Y
    out_y += output_offset_in_concat_axis;
#elif CONCAT_Z
    out_z += output_offset_in_concat_axis;
#elif CONCAT_W
    out_w += output_offset_in_concat_axis;
#elif CONCAT_FEATURE
    out_f += output_offset_in_concat_axis;
#elif CONCAT_BATCH
    out_b += output_offset_in_concat_axis;
#else
#   error concatenation_gpu_simple_ref.cl: Unrecognized concat axis.
#endif

    const ulong input_offset  = CONCAT_GET_OFFSET(INPUT0, b, f, w, z, y, x);
    const ulong output_offset = CONCAT_GET_OFFSET(OUTPUT, out_b, out_f, out_w, out_z, out_y, out_x);

    MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE) in_vec = CAT(vload, VEC_SIZE)(0, input + (size_t)input_offset);
#if PURE_VECTOR_COPY
    CAT(vstore, VEC_SIZE)(in_vec, 0, output + (size_t)output_offset);
#else
    MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out_vec;
    out_vec.s0 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s0), ACTIVATION_PARAMS));
    out_vec.s1 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s1), ACTIVATION_PARAMS));
#if VEC_SIZE >= 4
    out_vec.s2 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s2), ACTIVATION_PARAMS));
    out_vec.s3 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s3), ACTIVATION_PARAMS));
#endif
#if VEC_SIZE >= 8
    out_vec.s4 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s4), ACTIVATION_PARAMS));
    out_vec.s5 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s5), ACTIVATION_PARAMS));
    out_vec.s6 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s6), ACTIVATION_PARAMS));
    out_vec.s7 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s7), ACTIVATION_PARAMS));
#endif
    CAT(vstore, VEC_SIZE)(out_vec, 0, output + (size_t)output_offset);
#endif
}
#endif // CONCAT_MULTI_INPUT

#undef CONCAT_GET_OFFSET
#else // CONCAT_VEC_OPT
KERNEL (concatenation_gpu_ref)(
    OPTIONAL_SHAPE_INFO_ARG
    __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    uint output_offset_in_concat_axis
#if HAS_FUSED_OPS_DECLS
    , FUSED_OPS_DECLS
#endif
)
{
    const uint x = (uint)get_global_id(0) % INPUT0_SIZE_X;
    const uint y = (uint)get_global_id(0) / INPUT0_SIZE_X;
    uint gid1 = (uint)get_global_id(1);
    const uint z = gid1 % INPUT0_SIZE_Z;
    gid1 /= INPUT0_SIZE_Z;
    const uint w = gid1 % INPUT0_SIZE_W;
    gid1 /= INPUT0_SIZE_W;
    const uint u = gid1 % INPUT0_SIZE_U;
    gid1 /= INPUT0_SIZE_U;
    const uint v = gid1;
    const uint f = (uint)get_global_id(2) % INPUT0_FEATURE_NUM;
    const uint b = (uint)get_global_id(2) / INPUT0_FEATURE_NUM;

    uint out_x = x;
    uint out_y = y;
    uint out_z = z;
    uint out_w = w;
    uint out_u = u;
    uint out_v = v;
    uint out_f = f;
    uint out_b = b;

#if CONCAT_X
    out_x += output_offset_in_concat_axis;
#elif CONCAT_Y
    out_y += output_offset_in_concat_axis;
#elif CONCAT_Z
    out_z += output_offset_in_concat_axis;
#elif CONCAT_W
    out_w += output_offset_in_concat_axis;
#elif CONCAT_U
    out_u += output_offset_in_concat_axis;
#elif CONCAT_V
    out_v += output_offset_in_concat_axis;
#elif CONCAT_FEATURE
    out_f += output_offset_in_concat_axis;
#elif CONCAT_BATCH
    out_b += output_offset_in_concat_axis;
#else
#   error concatenation_gpu_bfzyx_ref.cl: Unrecognized concat axis.
#endif

    uint input_offset  = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b, f, v, u, w, z, y, x);
    uint output_offset = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR out_b, out_f, out_v, out_u, out_w, out_z, out_y, out_x);

    INPUT0_COMPUTE_TYPE result = DECODE_INPUT0_COMPUTE_TYPE(input[input_offset]);

#if HAS_FUSED_OPS
    FUSED_OPS;
    output[output_offset] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
#else
    output[output_offset] = TO_OUTPUT_TYPE(ACTIVATION(result, ACTIVATION_PARAMS));
#endif
}
#endif // CONCAT_VEC_OPT
