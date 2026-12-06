// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

#ifdef STRIDE_TYPE
inline void FUNC(get_slice_step)(OPTIONAL_SHAPE_INFO_ARG
                                 const __global STRIDE_TYPE* stride,
                                 int* step_batch, int* step_feature,
                                 int* step_w, int* step_z, int* step_y, int* step_x)
{
    const uint batch_index = DIM_IDX_BATCH;
    const uint feature_index = DIM_IDX_FEATURE;
#if OUTPUT_DIMS == 4
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#elif OUTPUT_DIMS == 5
    const uint z_index = DIM_IDX_Z;
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#elif OUTPUT_DIMS == 6
    const uint w_index = DIM_IDX_W;
    const uint z_index = DIM_IDX_Z;
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#endif

    *step_batch = batch_index < STRIDE_DIMS ? stride[batch_index] : 1;
    *step_feature = feature_index < STRIDE_DIMS ? stride[feature_index] : 1;
#if OUTPUT_DIMS == 4
    *step_w = 1;
    *step_z = 1;
#elif OUTPUT_DIMS == 5
    *step_w = 1;
    *step_z = z_index < STRIDE_DIMS ? stride[z_index] : 1;
#elif OUTPUT_DIMS == 6
    *step_w = w_index < STRIDE_DIMS ? stride[w_index] : 1;
    *step_z = z_index < STRIDE_DIMS ? stride[z_index] : 1;
#endif
    *step_y = y_index < STRIDE_DIMS ? stride[y_index] : 1;
    *step_x = x_index < STRIDE_DIMS ? stride[x_index] : 1;
}
#endif // STRIDE_TYPE

#ifdef END_TYPE
inline void FUNC(get_slice_end)(OPTIONAL_SHAPE_INFO_ARG
                                const __global END_TYPE* end,
                                int* end_batch, int* end_feature,
                                int* end_w, int* end_z, int* end_y, int* end_x)
{
    const uint out_batch_num = INPUT0_BATCH_NUM;
    const uint out_feature_num = INPUT0_FEATURE_NUM;
    const uint out_w_num = INPUT0_SIZE_W;
    const uint out_z_num = INPUT0_SIZE_Z;
    const uint out_y_num = INPUT0_SIZE_Y;
    const uint out_x_num = INPUT0_SIZE_X;
    const uint batch_index = DIM_IDX_BATCH;
    const uint feature_index = DIM_IDX_FEATURE;
#if OUTPUT_DIMS == 4
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#elif OUTPUT_DIMS == 5
    const uint z_index = DIM_IDX_Z;
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#elif OUTPUT_DIMS == 6
    const uint w_index = DIM_IDX_W;
    const uint z_index = DIM_IDX_Z;
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#endif
    *end_batch = (END_BATCH == 0) ? (batch_index < END_DIMS ? end[batch_index] : 0) : TO_END_TYPE(out_batch_num);
    *end_feature = (END_FEATURE == 0) ? (feature_index < END_DIMS ? end[feature_index] : 0) : TO_END_TYPE(out_feature_num);
#if OUTPUT_DIMS == 6
    *end_w = (END_W == 0) ? (w_index < END_DIMS ? end[w_index] : 0) : TO_END_TYPE(out_w_num);
    *end_z = (END_Z == 0) ? (z_index < END_DIMS ? end[z_index] : 0) : TO_END_TYPE(out_z_num);
#elif OUTPUT_DIMS == 5
    *end_z = (END_Z == 0) ? (z_index < END_DIMS ? end[z_index] : 0) : TO_END_TYPE(out_z_num);
#endif
    *end_y = (END_Y == 0) ? (y_index < END_DIMS ? end[y_index] : 0) : TO_END_TYPE(out_y_num);
    *end_x = (END_X == 0) ? (x_index < END_DIMS ? end[x_index] : 0) : TO_END_TYPE(out_x_num);
}
#endif // END_TYPE

#ifdef BEGIN_TYPE
inline void FUNC(get_slice_begin)(OPTIONAL_SHAPE_INFO_ARG
                                  const __global BEGIN_TYPE* begin,
                                  int* begin_batch, int* begin_feature,
                                  int* begin_w, int* begin_z, int* begin_y, int* begin_x)
{
    const uint batch_index = DIM_IDX_BATCH;
    const uint feature_index = DIM_IDX_FEATURE;
#if OUTPUT_DIMS == 4
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#elif OUTPUT_DIMS == 5
    const uint z_index = DIM_IDX_Z;
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#elif OUTPUT_DIMS == 6
    const uint w_index = DIM_IDX_W;
    const uint z_index = DIM_IDX_Z;
    const uint y_index = DIM_IDX_Y;
    const uint x_index = DIM_IDX_X;
#endif

    *begin_batch = (BEGIN_BATCH == 0) ? (batch_index < BEGIN_DIMS ? begin[batch_index] : 0) : 0;
    *begin_feature = (BEGIN_FEATURE == 0) ? (feature_index < BEGIN_DIMS ? begin[feature_index] : 0) : 0;
#if OUTPUT_DIMS == 6
    *begin_w = (BEGIN_W == 0) ? (w_index < BEGIN_DIMS ? begin[w_index] : 0) : 0;
    *begin_z = (BEGIN_Z == 0) ? (z_index < BEGIN_DIMS ? begin[z_index] : 0) : 0;
#elif OUTPUT_DIMS == 5
    *begin_z = (BEGIN_Z == 0) ? (z_index < BEGIN_DIMS ? begin[z_index] : 0) : 0;
#endif
    *begin_y = (BEGIN_Y == 0) ? (y_index < BEGIN_DIMS ? begin[y_index] : 0) : 0;
    *begin_x = (BEGIN_X == 0) ? (x_index < BEGIN_DIMS ? begin[x_index] : 0) : 0;
}
#endif // BEGIN_TYPE



#ifdef SHRINK_MODE
inline void FUNC(calculate_index)(int* step, int* begin_num, int* end_num, const uint out_num, const int shrink)
{
    if (shrink)
    {
        int real_begin = *begin_num < 0 ? *begin_num + out_num : *begin_num;
        *begin_num = real_begin;
        *end_num = real_begin + 1;
        *step = 1;
    }
    else
#else
inline void FUNC(calculate_index)(int* step, int* begin_num, int* end_num, const uint out_num)
{
#endif
    {
        int real_begin = *begin_num < 0 ? *begin_num + out_num : *begin_num;
        int real_end = *end_num < 0 ? *end_num + out_num : *end_num;
        if (*step < 0) {
            real_begin = max((int)(0), min((int)(out_num - 1), real_begin));
            real_end = max((int)(-1), min((int)out_num, real_end));
            if (real_begin < real_end) { // for reversing
                const int real_stride = -(*step);
                real_end -= max((int)(0), real_end - 1 - real_begin) % real_stride;
                int tmp = real_begin;
                real_begin = --real_end;
                real_end = --tmp;
            }
        } else {
            real_begin = max((int)(0), min((int)out_num, real_begin));
            real_end = max((int)(0), min((int)out_num, real_end));
            if (real_begin > real_end) { // for reversing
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
}

#ifdef STRIDED_SLICE_VEC_OPT
#if !STATIC_SLICE_PARAMS
inline void FUNC(calculate_index_opt)(int* step, int* begin_num, int* end_num, const uint out_num)
{
    if (*step == 1 && *begin_num >= 0 && *end_num >= *begin_num) {
        *begin_num = min((int)out_num, *begin_num);
        return;
    }
    FUNC_CALL(calculate_index)(step, begin_num, end_num, out_num);
}
#endif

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

#if STATIC_SLICE_PARAMS
    const int begin_batch = STATIC_BEGIN_BATCH;
    const int begin_feature = STATIC_BEGIN_FEATURE;
    const int begin_w = STATIC_BEGIN_W;
    const int begin_z = STATIC_BEGIN_Z;
    const int begin_y = STATIC_BEGIN_Y;
    const int begin_x = STATIC_BEGIN_X;
    const int step_batch = STATIC_STEP_BATCH;
    const int step_feature = STATIC_STEP_FEATURE;
    const int step_w = STATIC_STEP_W;
    const int step_z = STATIC_STEP_Z;
    const int step_y = STATIC_STEP_Y;
    const int step_x = STATIC_STEP_X;
#else
    int step_batch = 0, step_feature = 0, step_w = 0, step_z = 0, step_y = 0, step_x = 0;
    int begin_batch = 0, begin_feature = 0, begin_w = 0, begin_z = 0, begin_y = 0, begin_x = 0;
    int end_batch = 0, end_feature = 0, end_w = 0, end_z = 0, end_y = 0, end_x = 0;

#ifdef STRIDE_TYPE
    FUNC_CALL(get_slice_step)(OPTIONAL_SHAPE_INFO_TENSOR stride, &step_batch, &step_feature, &step_w, &step_z, &step_y, &step_x);
#else
    step_batch = SLICE_STEPS_BATCH;
    step_feature = SLICE_STEPS_FEATURE;
    step_w = SLICE_STEPS_W;
    step_z = SLICE_STEPS_Z;
    step_y = SLICE_STEPS_Y;
    step_x = SLICE_STEPS_X;
#endif

#ifdef BEGIN_TYPE
    FUNC_CALL(get_slice_begin)(OPTIONAL_SHAPE_INFO_TENSOR begin, &begin_batch, &begin_feature, &begin_w, &begin_z, &begin_y, &begin_x);
#else
    begin_batch = SLICE_BEGIN_BATCH;
    begin_feature = SLICE_BEGIN_FEATURE;
    begin_w = SLICE_BEGIN_W;
    begin_z = SLICE_BEGIN_Z;
    begin_y = SLICE_BEGIN_Y;
    begin_x = SLICE_BEGIN_X;
#endif

#ifdef END_TYPE
    FUNC_CALL(get_slice_end)(OPTIONAL_SHAPE_INFO_TENSOR end, &end_batch, &end_feature, &end_w, &end_z, &end_y, &end_x);
#else
    end_batch = SLICE_END_BATCH;
    end_feature = SLICE_END_FEATURE;
    end_w = SLICE_END_W;
    end_z = SLICE_END_Z;
    end_y = SLICE_END_Y;
    end_x = SLICE_END_X;
#endif

#if defined(BEGIN_TYPE) && defined(END_TYPE) && (BEGIN_BATCH != 0) && (END_BATCH != 0)
    if (step_batch != 1) {
        FUNC_CALL(calculate_index_opt)(&step_batch, &begin_batch, &end_batch, INPUT0_BATCH_NUM);
    }
#else
    FUNC_CALL(calculate_index_opt)(&step_batch, &begin_batch, &end_batch, INPUT0_BATCH_NUM);
#endif

#if defined(BEGIN_TYPE) && defined(END_TYPE) && (BEGIN_FEATURE != 0) && (END_FEATURE != 0)
    if (step_feature != 1) {
        FUNC_CALL(calculate_index_opt)(&step_feature, &begin_feature, &end_feature, INPUT0_FEATURE_NUM);
    }
#else
    FUNC_CALL(calculate_index_opt)(&step_feature, &begin_feature, &end_feature, INPUT0_FEATURE_NUM);
#endif

#if OUTPUT_DIMS == 6
#if defined(BEGIN_TYPE) && defined(END_TYPE) && (BEGIN_W != 0) && (END_W != 0)
    if (step_w != 1) {
        FUNC_CALL(calculate_index_opt)(&step_w, &begin_w, &end_w, INPUT0_SIZE_W);
    }
#else
    FUNC_CALL(calculate_index_opt)(&step_w, &begin_w, &end_w, INPUT0_SIZE_W);
#endif
#endif

#if OUTPUT_DIMS >= 5
#if defined(BEGIN_TYPE) && defined(END_TYPE) && (BEGIN_Z != 0) && (END_Z != 0)
    if (step_z != 1) {
        FUNC_CALL(calculate_index_opt)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
    }
#else
    FUNC_CALL(calculate_index_opt)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
#endif
#endif

#if defined(BEGIN_TYPE) && defined(END_TYPE) && (BEGIN_Y != 0) && (END_Y != 0)
    if (step_y != 1) {
        FUNC_CALL(calculate_index_opt)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
    }
#else
    FUNC_CALL(calculate_index_opt)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
#endif

#if defined(BEGIN_TYPE) && defined(END_TYPE) && (BEGIN_X != 0) && (END_X != 0)
    if (step_x != 1) {
        FUNC_CALL(calculate_index_opt)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);
    }
#else
    FUNC_CALL(calculate_index_opt)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);
#endif
#endif // STATIC_SLICE_PARAMS

    uint x = 0;
    uint y = 0;
#if OUTPUT_DIMS >= 5
    uint z = 0;
#endif
#if OUTPUT_DIMS == 6
    uint w = 0;
#endif
    uint feature = 0;
    uint batch = 0;

    if (total_vec_blocks <= (ulong)0xffffffffu) {
        const uint lid32 = (uint)linear_id;
        const uint vb32 = (uint)vec_blocks;
#if VEC_AXIS_X
        x = (lid32 % vb32) * VEC_SIZE;
        uint rem = lid32 / vb32;
        y = rem % (uint)OUTPUT_SIZE_Y;
        rem /= (uint)OUTPUT_SIZE_Y;
#else
        y = (lid32 % vb32) * VEC_SIZE;
        uint rem = lid32 / vb32;
#endif
#if OUTPUT_DIMS == 5
        z = rem % (uint)OUTPUT_SIZE_Z;
        rem /= (uint)OUTPUT_SIZE_Z;
#elif OUTPUT_DIMS == 6
        z = rem % (uint)OUTPUT_SIZE_Z;
        rem /= (uint)OUTPUT_SIZE_Z;
        w = rem % (uint)OUTPUT_SIZE_W;
        rem /= (uint)OUTPUT_SIZE_W;
#endif
        feature = rem % (uint)OUTPUT_FEATURE_NUM;
        batch = rem / (uint)OUTPUT_FEATURE_NUM;
    } else {
#if VEC_AXIS_X
        x = (uint)(linear_id % vec_blocks) * VEC_SIZE;
        ulong rem = linear_id / vec_blocks;
        y = (uint)(rem % (ulong)OUTPUT_SIZE_Y);
        rem /= (ulong)OUTPUT_SIZE_Y;
#else
        y = (uint)(linear_id % vec_blocks) * VEC_SIZE;
        ulong rem = linear_id / vec_blocks;
#endif
#if OUTPUT_DIMS == 5
        z = (uint)(rem % (ulong)OUTPUT_SIZE_Z);
        rem /= (ulong)OUTPUT_SIZE_Z;
#elif OUTPUT_DIMS == 6
        z = (uint)(rem % (ulong)OUTPUT_SIZE_Z);
        rem /= (ulong)OUTPUT_SIZE_Z;
        w = (uint)(rem % (ulong)OUTPUT_SIZE_W);
        rem /= (ulong)OUTPUT_SIZE_W;
#endif
        feature = (uint)(rem % (ulong)OUTPUT_FEATURE_NUM);
        batch = (uint)(rem / (ulong)OUTPUT_FEATURE_NUM);
    }

#if OUTPUT_DIMS == 4
    const ulong output_index = (ulong)OUTPUT_GET_INDEX((ulong)batch, (ulong)feature, (ulong)y, (ulong)x);
#elif OUTPUT_DIMS == 5
    const ulong output_index = (ulong)OUTPUT_GET_INDEX((ulong)batch, (ulong)feature, (ulong)z, (ulong)y, (ulong)x);
#elif OUTPUT_DIMS == 6
    const ulong output_index = (ulong)OUTPUT_GET_INDEX((ulong)batch, (ulong)feature, (ulong)w, (ulong)z, (ulong)y, (ulong)x);
#endif

    const ulong in_b = (ulong)(uint)(begin_batch + (int)batch * step_batch);
    const ulong in_f = (ulong)(uint)(begin_feature + (int)feature * step_feature);
#if OUTPUT_DIMS >= 5
    const ulong in_z = (ulong)(uint)(begin_z + (int)z * step_z);
#endif
#if OUTPUT_DIMS == 6
    const ulong in_w = (ulong)(uint)(begin_w + (int)w * step_w);
#endif

#if VEC_AXIS_X
    const bool unit_vec_stride = (step_x == 1);
#else
    const bool unit_vec_stride = (step_y == 1);
#endif

    if (unit_vec_stride) {
        const ulong in_y = (ulong)(uint)(begin_y + (int)y * step_y);
        const ulong in_x = (ulong)(uint)(begin_x + (int)x * step_x);
#if OUTPUT_DIMS == 4
        const ulong input_index = (ulong)INPUT0_GET_INDEX(in_b, in_f, in_y, in_x);
#elif OUTPUT_DIMS == 5
        const ulong input_index = (ulong)INPUT0_GET_INDEX(in_b, in_f, in_z, in_y, in_x);
#elif OUTPUT_DIMS == 6
        const ulong input_index = (ulong)INPUT0_GET_INDEX(in_b, in_f, in_w, in_z, in_y, in_x);
#endif
        MAKE_VECTOR_TYPE(INPUT0_TYPE, VEC_SIZE) in_vec = CAT(vload, VEC_SIZE)(0, input + (size_t)input_index);
#if PURE_VECTOR_COPY
        CAT(vstore, VEC_SIZE)(in_vec, 0, output + (size_t)output_index);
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
        CAT(vstore, VEC_SIZE)(out_vec, 0, output + (size_t)output_index);
#endif
    } else {
        // Dynamic runtime stride != 1 fallback (handles non-unit and negative reverse strides).
        unroll_for (uint v = 0; v < VEC_SIZE; ++v) {
#if VEC_AXIS_X
            const ulong cur_y = (ulong)y;
            const ulong cur_x = (ulong)(x + v);
#else
            const ulong cur_y = (ulong)(y + v);
            const ulong cur_x = (ulong)x;
#endif
            const ulong cur_in_y = (ulong)(uint)(begin_y + (int)cur_y * step_y);
            const ulong cur_in_x = (ulong)(uint)(begin_x + (int)cur_x * step_x);
#if OUTPUT_DIMS == 4
            const ulong cur_in_idx = (ulong)INPUT0_GET_INDEX(in_b, in_f, cur_in_y, cur_in_x);
            const ulong cur_out_idx = (ulong)OUTPUT_GET_INDEX((ulong)batch, (ulong)feature, cur_y, cur_x);
#elif OUTPUT_DIMS == 5
            const ulong cur_in_idx = (ulong)INPUT0_GET_INDEX(in_b, in_f, in_z, cur_in_y, cur_in_x);
            const ulong cur_out_idx = (ulong)OUTPUT_GET_INDEX((ulong)batch, (ulong)feature, (ulong)z, cur_y, cur_x);
#elif OUTPUT_DIMS == 6
            const ulong cur_in_idx = (ulong)INPUT0_GET_INDEX(in_b, in_f, in_w, in_z, cur_in_y, cur_in_x);
            const ulong cur_out_idx = (ulong)OUTPUT_GET_INDEX((ulong)batch, (ulong)feature, (ulong)w, (ulong)z, cur_y, cur_x);
#endif
            output[cur_out_idx] = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(input[cur_in_idx]), ACTIVATION_PARAMS));
        }
    }
}
#else // STRIDED_SLICE_VEC_OPT
KERNEL(strided_slice_ref)(OPTIONAL_SHAPE_INFO_ARG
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
    const uint batch = get_global_id(0);
    const uint feature = get_global_id(1);
    int step_batch = 0, step_feature = 0, step_w = 0, step_z = 0, step_y = 0, step_x = 0;
    int begin_batch = 0, begin_feature = 0, begin_w = 0, begin_z = 0, begin_y = 0, begin_x = 0;
    int end_batch = 0, end_feature = 0, end_w = 0, end_z = 0, end_y = 0, end_x = 0;

#ifdef STRIDE_TYPE
    FUNC_CALL(get_slice_step)(OPTIONAL_SHAPE_INFO_TENSOR stride, &step_batch, &step_feature, &step_w, &step_z, &step_y, &step_x);
#else // STRIDE_TYPE
    step_batch = SLICE_STEPS_BATCH;
    step_feature = SLICE_STEPS_FEATURE;
    step_w = SLICE_STEPS_W;
    step_z = SLICE_STEPS_Z;
    step_y = SLICE_STEPS_Y;
    step_x = SLICE_STEPS_X;
#endif // STRIDE_TYPE

#ifdef BEGIN_TYPE
    FUNC_CALL(get_slice_begin)(OPTIONAL_SHAPE_INFO_TENSOR begin, &begin_batch, &begin_feature, &begin_w, &begin_z, &begin_y, &begin_x);
#else // BEGIN_TYPE
    begin_batch = SLICE_BEGIN_BATCH;
    begin_feature = SLICE_BEGIN_FEATURE;
    begin_w = SLICE_BEGIN_W;
    begin_z = SLICE_BEGIN_Z;
    begin_y = SLICE_BEGIN_Y;
    begin_x = SLICE_BEGIN_X;
#endif // BEGIN_TYPE

#ifdef END_TYPE
    FUNC_CALL(get_slice_end)(OPTIONAL_SHAPE_INFO_TENSOR end, &end_batch, &end_feature, &end_w, &end_z, &end_y, &end_x);
#else // END_TYPE
    end_batch = SLICE_END_BATCH;
    end_feature = SLICE_END_FEATURE;
    end_w = SLICE_END_W;
    end_z = SLICE_END_Z;
    end_y = SLICE_END_Y;
    end_x = SLICE_END_X;
#endif // END_TYPE

#ifdef SHRINK_MODE
    FUNC_CALL(calculate_index)(&step_batch, &begin_batch, &end_batch, INPUT0_BATCH_NUM, SHRINK_BATCH);
    FUNC_CALL(calculate_index)(&step_feature, &begin_feature, &end_feature, INPUT0_FEATURE_NUM, SHRINK_FEATURE);
#if OUTPUT_DIMS == 4
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y, SHRINK_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X, SHRINK_X);
#elif OUTPUT_DIMS == 5
    FUNC_CALL(calculate_index)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z, SHRINK_Z);
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y, SHRINK_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X, SHRINK_X);
#elif OUTPUT_DIMS == 6
    FUNC_CALL(calculate_index)(&step_w, &begin_w, &end_w, INPUT0_SIZE_W, SHRINK_W);
    FUNC_CALL(calculate_index)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z, SHRINK_Z);
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y, SHRINK_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X, SHRINK_X);
#endif // OUTPUT_DIMS == 4
#else // SHRINK_MODE
    FUNC_CALL(calculate_index)(&step_batch, &begin_batch, &end_batch, INPUT0_BATCH_NUM);
    FUNC_CALL(calculate_index)(&step_feature, &begin_feature, &end_feature, INPUT0_FEATURE_NUM);
#if OUTPUT_DIMS == 4
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);
#elif OUTPUT_DIMS == 5
    FUNC_CALL(calculate_index)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);
#elif OUTPUT_DIMS == 6
    FUNC_CALL(calculate_index)(&step_w, &begin_w, &end_w, INPUT0_SIZE_W);
    FUNC_CALL(calculate_index)(&step_z, &begin_z, &end_z, INPUT0_SIZE_Z);
    FUNC_CALL(calculate_index)(&step_y, &begin_y, &end_y, INPUT0_SIZE_Y);
    FUNC_CALL(calculate_index)(&step_x, &begin_x, &end_x, INPUT0_SIZE_X);
#endif // OUTPUT_DIMS == 4
#endif // SHRINK_MODE

    const int slice_begin_batch = begin_batch;
    const int slice_begin_feature = begin_feature;
    const int slice_begin_w = begin_w;
    const int slice_begin_z = begin_z;
    const int slice_begin_y = begin_y;
    const int slice_begin_x = begin_x;

    const int slice_steps_batch = step_batch;
    const int slice_steps_feature = step_feature;
    const int slice_steps_w = step_w;
    const int slice_steps_z = step_z;
    const int slice_steps_y = step_y;
    const int slice_steps_x = step_x;

#if NEW_AXIS_MODE
    // If NEW_AXIS_MODE that just copy input to output
    const uint out_feature_gws = (uint)OUTPUT_FEATURE_NUM;
    const uint out_spatial_gws = (uint)(OUTPUT_SIZE_W * OUTPUT_SIZE_Z * OUTPUT_SIZE_Y * OUTPUT_SIZE_X);
    const uint linear_pos = (batch * out_feature_gws + feature) * out_spatial_gws + (uint)get_global_id(2);
    const uint spatial_size = INPUT0_SIZE_W * INPUT0_SIZE_Z *INPUT0_SIZE_Y * INPUT0_SIZE_X;
    const uint b_input = linear_pos / (INPUT0_FEATURE_NUM * spatial_size);
    const uint fwzyx_pos = linear_pos % (INPUT0_FEATURE_NUM * spatial_size);
    const uint f_input = fwzyx_pos / spatial_size;
#if INPUT0_DIMS == 4
    const uint w_input = 0;
    const uint z_input = 0;
    const uint yx_pos = fwzyx_pos % spatial_size;
    const uint y_input = yx_pos / INPUT0_SIZE_X;
    const uint x_input = yx_pos % INPUT0_SIZE_X;
#elif INPUT0_DIMS == 5
    const uint w_input = 0;
    const uint zyx_pos = fwzyx_pos % spatial_size;
    const uint z_input = zyx_pos / (INPUT0_SIZE_X * INPUT0_SIZE_Y);
    const uint yx_pos = zyx_pos % (INPUT0_SIZE_X * INPUT0_SIZE_Y);
    const uint y_input = yx_pos / INPUT0_SIZE_X;
    const uint x_input = yx_pos % INPUT0_SIZE_X;
#elif INPUT0_DIMS == 6
    const uint wzyx_pos = fwzyx_pos % spatial_size;
    const uint w_input = wzyx_pos / (INPUT0_SIZE_Z * INPUT0_SIZE_Y * INPUT0_SIZE_X);
    const uint zyx_pos = wzyx_pos % (INPUT0_SIZE_Z * INPUT0_SIZE_Y * INPUT0_SIZE_X );
    const uint z_input = zyx_pos / (INPUT0_SIZE_Y * INPUT0_SIZE_X);
    const uint yx_pos = zyx_pos % (INPUT0_SIZE_Y * INPUT0_SIZE_X);
    const uint y_input = yx_pos / INPUT0_SIZE_X;
    const uint x_input = yx_pos % INPUT0_SIZE_X;
#endif

    const uint input_index = INPUT0_OFFSET +
        b_input * INPUT0_BATCH_PITCH +
        f_input * INPUT0_FEATURE_PITCH +
        w_input * INPUT0_W_PITCH +
        z_input * INPUT0_Z_PITCH +
        y_input * INPUT0_Y_PITCH +
        x_input * INPUT0_X_PITCH;

#if OUTPUT_DIMS == 4
    const uint y = (uint)get_global_id(2) / OUTPUT_SIZE_X;
    const uint x = (uint)get_global_id(2) % OUTPUT_SIZE_X;
    const uint output_index = OUTPUT_GET_INDEX(batch, feature, y, x);
#elif OUTPUT_DIMS == 5
    const uint yx = (uint)get_global_id(2) % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint z = (uint)get_global_id(2) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
    const uint output_index = OUTPUT_GET_INDEX(batch, feature, z, y, x);
#elif OUTPUT_DIMS == 6
    const uint zyx = (uint)get_global_id(2) % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint w = (uint)get_global_id(2) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint z = zyx / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint yx = zyx % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
    const uint output_index = OUTPUT_GET_INDEX(batch, feature, w, z, y, x);
#endif

#if HAS_FUSED_OPS
    INPUT0_TYPE input_data = input[input_index];
    FUSED_OPS;
    output[output_index] = FUSED_OPS_RESULT;
#else
    output[output_index] = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(input[input_index]), ACTIVATION_PARAMS));
#endif

#else // NEW_AXIS_MODE
#if OUTPUT_DIMS == 4
    const uint w = 0;
    const uint z = 0;
    const uint y = get_global_id(2) / OUTPUT_SIZE_X;
    const uint x = get_global_id(2) % OUTPUT_SIZE_X;
#elif OUTPUT_DIMS == 5
    const uint w = 0;
    const uint yx = get_global_id(2) % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint z = get_global_id(2) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
#elif OUTPUT_DIMS == 6
    const uint zyx = (uint)get_global_id(2) % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint w = (uint)get_global_id(2) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint z = zyx / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint yx = zyx % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
#endif

#if SHRINK_MODE
    const uint in_indices[] = {INPUT_INDICES_ORDER};
    const uint input_index = INPUT0_OFFSET +
        (slice_begin_batch + in_indices[0] * slice_steps_batch) * INPUT0_BATCH_PITCH +
        (slice_begin_feature + in_indices[1] * slice_steps_feature) * INPUT0_FEATURE_PITCH +
    #if INPUT0_DIMS == 6
        (slice_begin_w + in_indices[2] * slice_steps_w) * INPUT0_W_PITCH +
        (slice_begin_z + in_indices[3] * slice_steps_z) * INPUT0_Z_PITCH +
        (slice_begin_y + in_indices[4] * slice_steps_y) * INPUT0_Y_PITCH +
        (slice_begin_x + in_indices[5] * slice_steps_x) * INPUT0_X_PITCH;
    #elif INPUT0_DIMS == 5
        (slice_begin_z + in_indices[2] * slice_steps_z) * INPUT0_Z_PITCH +
        (slice_begin_y + in_indices[3] * slice_steps_y) * INPUT0_Y_PITCH +
        (slice_begin_x + in_indices[4] * slice_steps_x) * INPUT0_X_PITCH;
    #else
        (slice_begin_y + in_indices[2] * slice_steps_y) * INPUT0_Y_PITCH +
        (slice_begin_x + in_indices[3] * slice_steps_x) * INPUT0_X_PITCH;
    #endif
#else // SHRINK_MODE
    const uint input_index = INPUT0_OFFSET +
            (slice_begin_batch + batch * slice_steps_batch) * INPUT0_BATCH_PITCH +
            (slice_begin_feature + feature * slice_steps_feature) * INPUT0_FEATURE_PITCH +
    #if INPUT0_DIMS == 6
            (slice_begin_w + w * slice_steps_w) * INPUT0_W_PITCH +
            (slice_begin_z + z * slice_steps_z) * INPUT0_Z_PITCH +
            (slice_begin_y + y * slice_steps_y) * INPUT0_Y_PITCH +
            (slice_begin_x + x * slice_steps_x) * INPUT0_X_PITCH;
    #elif INPUT0_DIMS == 5
            (slice_begin_z + z * slice_steps_z) * INPUT0_Z_PITCH +
            (slice_begin_y + y * slice_steps_y) * INPUT0_Y_PITCH +
            (slice_begin_x + x * slice_steps_x) * INPUT0_X_PITCH;
    #else
            (slice_begin_y + y * slice_steps_y) * INPUT0_Y_PITCH +
            (slice_begin_x + x * slice_steps_x) * INPUT0_X_PITCH;
    #endif
#endif // SHRINK_MODE

    const uint output_index = OUTPUT_OFFSET +
            batch * OUTPUT_BATCH_PITCH +
            feature * OUTPUT_FEATURE_PITCH +
            w * OUTPUT_W_PITCH +
            z * OUTPUT_Z_PITCH +
            y * OUTPUT_Y_PITCH +
            x * OUTPUT_X_PITCH;

#if HAS_FUSED_OPS
    INPUT0_TYPE input_data = input[input_index];
    FUSED_OPS;
    output[output_index] = FUSED_OPS_RESULT;
#else
    output[output_index] = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(input[input_index]), ACTIVATION_PARAMS));
#endif
#endif // NEW_AXIS_MODE
}
#endif // STRIDED_SLICE_VEC_OPT
