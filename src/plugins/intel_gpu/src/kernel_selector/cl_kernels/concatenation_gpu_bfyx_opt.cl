// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

KERNEL(concatenation_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    uint output_offset_in_concat_axis
)
{
#if defined(VEC_AXIS_FEATURE)
    const uint f = (uint)get_global_id(0) * (uint)VEC_SIZE;
    const uint b = (uint)get_global_id(2);
    const uint x = 0;
    const uint y = 0;
#if INPUT0_DIMS == 5
    const uint z = 0;
#endif

#elif defined(VEC_AXIS_Z)
    const uint z = (uint)get_global_id(0) * (uint)VEC_SIZE;
    const uint x = 0;
    const uint y = 0;
    const uint f = (uint)get_global_id(1);
    const uint b = (uint)get_global_id(2);

#elif defined(VEC_AXIS_Y)
    const uint spatial_vec = (uint)get_global_id(0);
    const uint x = 0;
#if INPUT0_DIMS == 5
    const uint y = (spatial_vec % (uint)STATIC_C_BLOCKS) * (uint)VEC_SIZE;
    const uint z = spatial_vec / (uint)STATIC_C_BLOCKS;
#else
    const uint y = spatial_vec * (uint)VEC_SIZE;
#endif
    const uint f = (uint)get_global_id(1);
    const uint b = (uint)get_global_id(2);

#elif defined(VEC_AXIS_X)
    const uint spatial_vec = (uint)get_global_id(0);
    const uint x = (spatial_vec % (uint)STATIC_C_BLOCKS) * (uint)VEC_SIZE;
    const uint yz = spatial_vec / (uint)STATIC_C_BLOCKS;
#if INPUT0_DIMS == 5
    const uint y = yz % (uint)INPUT0_SIZE_Y;
    const uint z = yz / (uint)INPUT0_SIZE_Y;
#else
    const uint y = yz;
#endif
    const uint f = (uint)get_global_id(1);
    const uint b = (uint)get_global_id(2);

#else
#error concatenation_gpu_bfyx_opt.cl: Unsupported vector axis.
#endif

    uint out_x = x;
    uint out_y = y;
#if INPUT0_DIMS == 5
    uint out_z = z;
#endif
    uint out_f = f;
    uint out_b = b;

#if CONCAT_X
    out_x += output_offset_in_concat_axis;
#elif CONCAT_Y
    out_y += output_offset_in_concat_axis;
#elif CONCAT_Z
#if INPUT0_DIMS == 5
    out_z += output_offset_in_concat_axis;
#endif
#elif CONCAT_FEATURE
    out_f += output_offset_in_concat_axis;
#elif CONCAT_BATCH
    out_b += output_offset_in_concat_axis;
#else
#error concatenation_gpu_bfyx_opt.cl: Unrecognized concat axis.
#endif

#if INPUT0_DIMS == 5
#   if defined(INPUT0_CONTIGUOUS)
    const size_t input_offset =
        ((((size_t)b * (size_t)INPUT0_FEATURE_NUM + (size_t)f) * (size_t)INPUT0_SIZE_Z + (size_t)z) *
             (size_t)INPUT0_SIZE_Y +
         (size_t)y) *
            (size_t)INPUT0_SIZE_X +
        (size_t)x;
#   else
    const size_t input_offset = INPUT0_GET_INDEX((size_t)b, (size_t)f, (size_t)z, (size_t)y, (size_t)x);
#   endif
#   if defined(OUTPUT_CONTIGUOUS)
    const size_t output_offset =
        ((((size_t)out_b * (size_t)OUTPUT_FEATURE_NUM + (size_t)out_f) * (size_t)OUTPUT_SIZE_Z + (size_t)out_z) *
             (size_t)OUTPUT_SIZE_Y +
         (size_t)out_y) *
            (size_t)OUTPUT_SIZE_X +
        (size_t)out_x;
#   else
    const size_t output_offset = OUTPUT_GET_INDEX((size_t)out_b, (size_t)out_f, (size_t)out_z, (size_t)out_y, (size_t)out_x);
#   endif
#else
#   if defined(INPUT0_CONTIGUOUS)
    const size_t input_offset =
        (((size_t)b * (size_t)INPUT0_FEATURE_NUM + (size_t)f) * (size_t)INPUT0_SIZE_Y + (size_t)y) *
            (size_t)INPUT0_SIZE_X +
        (size_t)x;
#   else
    const size_t input_offset = INPUT0_GET_INDEX((size_t)b, (size_t)f, (size_t)y, (size_t)x);
#   endif
#   if defined(OUTPUT_CONTIGUOUS)
    const size_t output_offset =
        (((size_t)out_b * (size_t)OUTPUT_FEATURE_NUM + (size_t)out_f) * (size_t)OUTPUT_SIZE_Y + (size_t)out_y) *
            (size_t)OUTPUT_SIZE_X +
        (size_t)out_x;
#   else
    const size_t output_offset = OUTPUT_GET_INDEX((size_t)out_b, (size_t)out_f, (size_t)out_y, (size_t)out_x);
#   endif
#endif

    typedef MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE) in_vec_t;
    typedef MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out_vec_t;

    const in_vec_t in_vec = CAT(vload, VEC_SIZE)(0, input + input_offset);

#if HAS_LEGACY_ACTIVATION
    out_vec_t out_vec;
    out_vec.s0 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s0), ACTIVATION_PARAMS));
    out_vec.s1 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s1), ACTIVATION_PARAMS));
    out_vec.s2 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s2), ACTIVATION_PARAMS));
    out_vec.s3 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s3), ACTIVATION_PARAMS));
#   if VEC_SIZE == 8
    out_vec.s4 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s4), ACTIVATION_PARAMS));
    out_vec.s5 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s5), ACTIVATION_PARAMS));
    out_vec.s6 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s6), ACTIVATION_PARAMS));
    out_vec.s7 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s7), ACTIVATION_PARAMS));
#   endif
#else
    const out_vec_t out_vec = TO_OUTPUT_VECTOR_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(in_vec, VEC_SIZE), ACTIVATION_PARAMS), VEC_SIZE);
#endif

    CAT(vstore, VEC_SIZE)(out_vec, 0, output + output_offset);
}
