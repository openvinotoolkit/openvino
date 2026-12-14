// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

#ifdef STRIDE_TYPE
inline void FUNC(get_slice_step)(OPTIONAL_SHAPE_INFO_ARG
                                 const __global STRIDE_TYPE* stride,
                                 int* step_batch, int* step_feature,
                                 int* step_z, int* step_y, int* step_x)
{
    const uint batch_index = DIM_IDX_BATCH;
    const uint feature_index = DIM_IDX_FEATURE;
#if OUTPUT_DIMS == 5
    const uint z_index = DIM_IDX_Z;
#endif
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;

    *step_batch = batch_index < STRIDE_DIMS ? stride[batch_index] : 1;
    *step_feature = feature_index < STRIDE_DIMS ? stride[feature_index] : 1;
#if OUTPUT_DIMS == 5
    *step_z = z_index < STRIDE_DIMS ? stride[z_index] : 1;
#else
    *step_z = 1;
#endif
    *step_y = y_index < STRIDE_DIMS ? stride[y_index] : 1;
    *step_x = x_index < STRIDE_DIMS ? stride[x_index] : 1;
}
#endif // STRIDE_TYPE

#ifdef END_TYPE
inline void FUNC(get_slice_end)(OPTIONAL_SHAPE_INFO_ARG
                                const __global END_TYPE* end,
                                int* end_batch, int* end_feature,
                                int* end_z, int* end_y, int* end_x)
{
    const uint out_batch_num = INPUT0_BATCH_NUM;
    const uint out_feature_num = INPUT0_FEATURE_NUM;
    const uint out_z_num = INPUT0_SIZE_Z;
    const uint out_y_num = INPUT0_SIZE_Y;
    const uint out_x_num = INPUT0_SIZE_X;
    const uint batch_index = DIM_IDX_BATCH;
    const uint feature_index = DIM_IDX_FEATURE;
#if OUTPUT_DIMS == 5
    const uint z_index = DIM_IDX_Z;
#endif
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;

    END_TYPE batch = batch_index < END_DIMS ? end[batch_index] : 0;
    END_TYPE feature = feature_index < END_DIMS ? end[feature_index] : 0;
#if OUTPUT_DIMS == 5
    END_TYPE z = z_index < END_DIMS ? end[z_index] : 0;
#endif
    END_TYPE y = y_index < END_DIMS ? end[y_index] : 0;
    END_TYPE x = x_index < END_DIMS ? end[x_index] : 0;

    *end_batch = (END_BATCH == 0) ? batch : TO_END_TYPE(out_batch_num);
    *end_feature = (END_FEATURE == 0) ? feature : TO_END_TYPE(out_feature_num);
#if OUTPUT_DIMS == 5
    *end_z = (END_Z == 0) ? z : TO_END_TYPE(out_z_num);
#else
    *end_z = 0;
#endif
    *end_y = (END_Y == 0) ? y : TO_END_TYPE(out_y_num);
    *end_x = (END_X == 0) ? x : TO_END_TYPE(out_x_num);
}
#endif // END_TYPE

#ifdef BEGIN_TYPE
inline void FUNC(get_slice_begin)(OPTIONAL_SHAPE_INFO_ARG
                                  const __global BEGIN_TYPE* begin,
                                  int* begin_batch, int* begin_feature,
                                  int* begin_z, int* begin_y, int* begin_x)
{
    const uint batch_index = DIM_IDX_BATCH;
    const uint feature_index = DIM_IDX_FEATURE;
#if OUTPUT_DIMS == 5
    const uint z_index = DIM_IDX_Z;
#endif
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;

    BEGIN_TYPE batch = batch_index < BEGIN_DIMS ? begin[batch_index] : 0;
    BEGIN_TYPE feature = feature_index < BEGIN_DIMS ? begin[feature_index] : 0;
#if OUTPUT_DIMS == 5
    BEGIN_TYPE z = z_index < BEGIN_DIMS ? begin[z_index] : 0;
#endif
    BEGIN_TYPE y = y_index < BEGIN_DIMS ? begin[y_index] : 0;
    BEGIN_TYPE x = x_index < BEGIN_DIMS ? begin[x_index] : 0;

    *begin_batch = (BEGIN_BATCH == 0) ? batch : 0;
    *begin_feature = (BEGIN_FEATURE == 0) ? feature : 0;
#if OUTPUT_DIMS == 5
    *begin_z = (BEGIN_Z == 0) ? z : 0;
#else
    *begin_z = 0;
#endif
    *begin_y = (BEGIN_Y == 0) ? y : 0;
    *begin_x = (BEGIN_X == 0) ? x : 0;
}
#endif // BEGIN_TYPE

inline void FUNC(calculate_index)(int* step, int* begin_num, int* end_num, const uint out_num)
{
    int real_begin = *begin_num < 0 ? *begin_num + (int)out_num : *begin_num;
    int real_end = *end_num < 0 ? *end_num + (int)out_num : *end_num;
    if (*step < 0) {
        real_begin = max((int)(0), min((int)(out_num - 1), real_begin));
        real_end = max((int)(-1), min((int)out_num, real_end));
        if (real_begin < real_end) {
            const int real_stride = -(*step);
            real_end -= max((int)(0), real_end - 1 - real_begin) % real_stride;
            int tmp = real_begin;
            real_begin = --real_end;
            real_end = --tmp;
        }
    } else {
        real_begin = max((int)(0), min((int)out_num, real_begin));
        real_end = max((int)(0), min((int)out_num, real_end));
        if (real_begin > real_end) {
            const int real_stride = *step;
            real_end += max((int)(0), real_begin - real_end - 1) % real_stride;
            int tmp = real_begin;
            real_begin = ++real_end;
            real_end = ++tmp;
            *step = -real_stride;
        }
    }
    *begin_num = real_begin;
    *end_num = real_end;
}

KERNEL(strided_slice_opt)(OPTIONAL_SHAPE_INFO_ARG
                          const __global INPUT0_TYPE* input,
#ifdef BEGIN_TYPE
                          const __global BEGIN_TYPE* begin,
#endif
#ifdef END_TYPE
                          const __global END_TYPE* end,
#endif
#ifdef STRIDE_TYPE
                          const __global STRIDE_TYPE* stride,
#endif
                          __global OUTPUT_TYPE* output)
{
    int step_batch = 0, step_feature = 0, step_z = 0, step_y = 0, step_x = 0;
    int begin_batch = 0, begin_feature = 0, begin_z = 0, begin_y = 0, begin_x = 0;
    int end_batch = 0, end_feature = 0, end_z = 0, end_y = 0, end_x = 0;

#ifdef STRIDE_TYPE
    FUNC_CALL(get_slice_step)(OPTIONAL_SHAPE_INFO_TENSOR stride, &step_batch, &step_feature, &step_z, &step_y, &step_x);
#else
    step_batch = SLICE_STEPS_BATCH;
    step_feature = SLICE_STEPS_FEATURE;
    step_z = SLICE_STEPS_Z;
    step_y = SLICE_STEPS_Y;
    step_x = SLICE_STEPS_X;
#endif

#ifdef BEGIN_TYPE
    FUNC_CALL(get_slice_begin)(OPTIONAL_SHAPE_INFO_TENSOR begin, &begin_batch, &begin_feature, &begin_z, &begin_y, &begin_x);
#else
    begin_batch = SLICE_BEGIN_BATCH;
    begin_feature = SLICE_BEGIN_FEATURE;
    begin_z = SLICE_BEGIN_Z;
    begin_y = SLICE_BEGIN_Y;
    begin_x = SLICE_BEGIN_X;
#endif

#ifdef END_TYPE
    FUNC_CALL(get_slice_end)(OPTIONAL_SHAPE_INFO_TENSOR end, &end_batch, &end_feature, &end_z, &end_y, &end_x);
#else
    end_batch = SLICE_END_BATCH;
    end_feature = SLICE_END_FEATURE;
    end_z = SLICE_END_Z;
    end_y = SLICE_END_Y;
    end_x = SLICE_END_X;
#endif

    FUNC_CALL(calculate_index)(&step_batch, &begin_batch, &end_batch, INPUT0_BATCH_NUM);
    FUNC_CALL(calculate_index)(&step_feature, &begin_feature, &end_feature, INPUT0_FEATURE_NUM);
#if OUTPUT_DIMS == 5
    FUNC_CALL(calculate_index)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
#endif
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);

    typedef MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) in_vec_t;
    typedef MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out_vec_t;

    in_vec_t in_vec;
    size_t out_idx = 0;

#if defined(VEC_AXIS_FEATURE)
    const uint feature = (uint)get_global_id(0) * VEC_SIZE;
    const uint batch = (uint)get_global_id(2);
    const size_t in_b = (size_t)(begin_batch + (int)batch * step_batch);
    const int in_f_base = begin_feature + (int)feature * step_feature;

    if (step_feature == 1) {
#if INPUT0_DIMS == 5
        const size_t in_idx = INPUT0_GET_INDEX(in_b, (size_t)in_f_base, (size_t)0, (size_t)0, (size_t)0);
#else
        const size_t in_idx = INPUT0_GET_INDEX(in_b, (size_t)in_f_base, (size_t)0, (size_t)0);
#endif
        in_vec = vload8(0, input + in_idx);
    } else {
        INPUT0_TYPE tmp_in[8];
        unroll_for (uint v = 0; v < 8; ++v) {
            const size_t in_f_v = (size_t)(in_f_base + (int)v * step_feature);
#if INPUT0_DIMS == 5
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f_v, (size_t)0, (size_t)0, (size_t)0)];
#else
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f_v, (size_t)0, (size_t)0)];
#endif
        }
        in_vec = (in_vec_t)(tmp_in[0], tmp_in[1], tmp_in[2], tmp_in[3],
                            tmp_in[4], tmp_in[5], tmp_in[6], tmp_in[7]);
    }
#if OUTPUT_DIMS == 5
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)0, (size_t)0, (size_t)0);
#else
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)0, (size_t)0);
#endif

#elif defined(VEC_AXIS_Z)
    const uint z = (uint)get_global_id(0) * VEC_SIZE;
    const uint feature = (uint)get_global_id(1);
    const uint batch = (uint)get_global_id(2);
    const size_t in_b = (size_t)(begin_batch + (int)batch * step_batch);
    const size_t in_f = (size_t)(begin_feature + (int)feature * step_feature);
    const int in_z_base = begin_z + (int)z * step_z;

    if (step_z == 1) {
        const size_t in_idx = INPUT0_GET_INDEX(in_b, in_f, (size_t)in_z_base, (size_t)0, (size_t)0);
        in_vec = vload8(0, input + in_idx);
    } else {
        INPUT0_TYPE tmp_in[8];
        unroll_for (uint v = 0; v < 8; ++v) {
            const size_t in_z_v = (size_t)(in_z_base + (int)v * step_z);
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f, in_z_v, (size_t)0, (size_t)0)];
        }
        in_vec = (in_vec_t)(tmp_in[0], tmp_in[1], tmp_in[2], tmp_in[3],
                            tmp_in[4], tmp_in[5], tmp_in[6], tmp_in[7]);
    }
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)z, (size_t)0, (size_t)0);

#elif defined(VEC_AXIS_Y)
    const uint spatial_vec = (uint)get_global_id(0);
    const uint feature = (uint)get_global_id(1);
    const uint batch = (uint)get_global_id(2);
#if OUTPUT_DIMS == 5
    const uint y_blocks = (uint)(OUTPUT_SIZE_Y / VEC_SIZE);
    const uint y = (spatial_vec % y_blocks) * VEC_SIZE;
    const uint z = spatial_vec / y_blocks;
    const size_t in_z = (size_t)(begin_z + (int)z * step_z);
#else
    const uint y = spatial_vec * VEC_SIZE;
#endif
    const size_t in_b = (size_t)(begin_batch + (int)batch * step_batch);
    const size_t in_f = (size_t)(begin_feature + (int)feature * step_feature);
    const int in_y_base = begin_y + (int)y * step_y;

    if (step_y == 1) {
#if INPUT0_DIMS == 5
        const size_t in_idx = INPUT0_GET_INDEX(in_b, in_f, in_z, (size_t)in_y_base, (size_t)0);
#else
        const size_t in_idx = INPUT0_GET_INDEX(in_b, in_f, (size_t)in_y_base, (size_t)0);
#endif
        in_vec = vload8(0, input + in_idx);
    } else {
        INPUT0_TYPE tmp_in[8];
        unroll_for (uint v = 0; v < 8; ++v) {
            const size_t in_y_v = (size_t)(in_y_base + (int)v * step_y);
#if INPUT0_DIMS == 5
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f, in_z, in_y_v, (size_t)0)];
#else
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f, in_y_v, (size_t)0)];
#endif
        }
        in_vec = (in_vec_t)(tmp_in[0], tmp_in[1], tmp_in[2], tmp_in[3],
                            tmp_in[4], tmp_in[5], tmp_in[6], tmp_in[7]);
    }
#if OUTPUT_DIMS == 5
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)z, (size_t)y, (size_t)0);
#else
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)y, (size_t)0);
#endif

#elif defined(VEC_AXIS_X)
    const uint spatial_vec = (uint)get_global_id(0);
    const uint feature = (uint)get_global_id(1);
    const uint batch = (uint)get_global_id(2);
    const uint x_blocks = (uint)(OUTPUT_SIZE_X / VEC_SIZE);
    const uint x = (spatial_vec % x_blocks) * VEC_SIZE;
    const uint yz = spatial_vec / x_blocks;
#if OUTPUT_DIMS == 5
    const uint y = yz % (uint)OUTPUT_SIZE_Y;
    const uint z = yz / (uint)OUTPUT_SIZE_Y;
    const size_t in_z = (size_t)(begin_z + (int)z * step_z);
#else
    const uint y = yz;
#endif
    const size_t in_b = (size_t)(begin_batch + (int)batch * step_batch);
    const size_t in_f = (size_t)(begin_feature + (int)feature * step_feature);
    const size_t in_y = (size_t)(begin_y + (int)y * step_y);
    const int in_x_base = begin_x + (int)x * step_x;

    if (step_x == 1) {
#if INPUT0_DIMS == 5
        const size_t in_idx = INPUT0_GET_INDEX(in_b, in_f, in_z, in_y, (size_t)in_x_base);
#else
        const size_t in_idx = INPUT0_GET_INDEX(in_b, in_f, in_y, (size_t)in_x_base);
#endif
        in_vec = vload8(0, input + in_idx);
    } else {
        INPUT0_TYPE tmp_in[8];
        unroll_for (uint v = 0; v < 8; ++v) {
            const size_t in_x_v = (size_t)(in_x_base + (int)v * step_x);
#if INPUT0_DIMS == 5
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f, in_z, in_y, in_x_v)];
#else
            tmp_in[v] = input[INPUT0_GET_INDEX(in_b, in_f, in_y, in_x_v)];
#endif
        }
        in_vec = (in_vec_t)(tmp_in[0], tmp_in[1], tmp_in[2], tmp_in[3],
                            tmp_in[4], tmp_in[5], tmp_in[6], tmp_in[7]);
    }
#if OUTPUT_DIMS == 5
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)z, (size_t)y, (size_t)x);
#else
    out_idx = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)y, (size_t)x);
#endif
#else
#error strided_slice_opt.cl: Unsupported vector axis
#endif

#if HAS_LEGACY_ACTIVATION
    out_vec_t out_vec;
    out_vec.s0 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s0), ACTIVATION_PARAMS));
    out_vec.s1 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s1), ACTIVATION_PARAMS));
    out_vec.s2 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s2), ACTIVATION_PARAMS));
    out_vec.s3 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s3), ACTIVATION_PARAMS));
    out_vec.s4 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s4), ACTIVATION_PARAMS));
    out_vec.s5 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s5), ACTIVATION_PARAMS));
    out_vec.s6 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s6), ACTIVATION_PARAMS));
    out_vec.s7 = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(in_vec.s7), ACTIVATION_PARAMS));
#else
    const out_vec_t out_vec = TO_OUTPUT_VECTOR_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_VECTOR_TYPE(in_vec, 8), ACTIVATION_PARAMS), 8);
#endif
    vstore8(out_vec, 0, output + out_idx);
}
