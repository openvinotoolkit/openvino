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
    END_TYPE batch = batch_index < END_DIMS ? end[batch_index] : 0;
    END_TYPE feature = feature_index < END_DIMS ? end[feature_index] : 0;
#if OUTPUT_DIMS == 6
    END_TYPE w = w_index < END_DIMS ? end[w_index] : 0;
    END_TYPE z = z_index < END_DIMS ? end[z_index] : 0;
#elif OUTPUT_DIMS == 5
    END_TYPE z = z_index < END_DIMS ? end[z_index] : 0;
#endif
    END_TYPE y = y_index < END_DIMS ? end[y_index] : 0;
    END_TYPE x = x_index < END_DIMS ? end[x_index] : 0;

    *end_batch = (END_BATCH == 0) ? batch : TO_END_TYPE(out_batch_num);
    *end_feature = (END_FEATURE == 0) ? feature : TO_END_TYPE(out_feature_num);
#if OUTPUT_DIMS == 6
    *end_w = (END_W == 0) ? w: TO_END_TYPE(out_w_num);
    *end_z = (END_Z == 0) ? z: TO_END_TYPE(out_z_num);
#elif OUTPUT_DIMS == 5
    *end_z = (END_Z == 0) ? z: TO_END_TYPE(out_z_num);
#endif
    *end_y = (END_Y == 0) ? y : TO_END_TYPE(out_y_num);
    *end_x = (END_X == 0) ? x : TO_END_TYPE(out_x_num);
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

    BEGIN_TYPE batch = batch_index < BEGIN_DIMS ? begin[batch_index] : 0;
    BEGIN_TYPE feature = feature_index < BEGIN_DIMS ? begin[feature_index] : 0;
#if OUTPUT_DIMS == 6
    BEGIN_TYPE w = w_index < BEGIN_DIMS ? begin[w_index] : 0;
    BEGIN_TYPE z = z_index < BEGIN_DIMS ? begin[z_index] : 0;
#elif OUTPUT_DIMS == 5
    BEGIN_TYPE z = z_index < BEGIN_DIMS ? begin[z_index] : 0;
#endif
    BEGIN_TYPE y = y_index < BEGIN_DIMS ? begin[y_index] : 0;
    BEGIN_TYPE x = x_index < BEGIN_DIMS ? begin[x_index] : 0;

    *begin_batch = (BEGIN_BATCH == 0) ? batch : 0;
    *begin_feature = (BEGIN_FEATURE == 0) ? feature : 0;
#if OUTPUT_DIMS == 6
    *begin_w = (BEGIN_W == 0) ? w: 0;
    *begin_z = (BEGIN_Z == 0) ? z: 0;
#elif OUTPUT_DIMS == 5
    *begin_z = (BEGIN_Z == 0) ? z: 0;
#endif
    *begin_y = (BEGIN_Y == 0) ? y : 0;
    *begin_x = (BEGIN_X == 0) ? x : 0;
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
    const uint spatial = (uint)get_global_id(0);
    const uint feature = (uint)get_global_id(1);
    const uint batch = (uint)get_global_id(2);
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
    const size_t out_feature_gws = (size_t)OUTPUT_FEATURE_NUM;
    const size_t out_spatial_gws = (size_t)OUTPUT_SIZE_W * (size_t)OUTPUT_SIZE_Z * (size_t)OUTPUT_SIZE_Y * (size_t)OUTPUT_SIZE_X;
    const size_t linear_pos = ((size_t)batch * out_feature_gws + (size_t)feature) * out_spatial_gws + (size_t)spatial;
    const size_t spatial_size = (size_t)INPUT0_SIZE_W * (size_t)INPUT0_SIZE_Z * (size_t)INPUT0_SIZE_Y * (size_t)INPUT0_SIZE_X;
    const size_t b_input = linear_pos / ((size_t)INPUT0_FEATURE_NUM * spatial_size);
    const size_t fwzyx_pos = linear_pos % ((size_t)INPUT0_FEATURE_NUM * spatial_size);
    const size_t f_input = fwzyx_pos / spatial_size;
#if INPUT0_DIMS == 4
    const size_t w_input = 0;
    const size_t z_input = 0;
    const size_t yx_pos = fwzyx_pos % spatial_size;
    const size_t y_input = yx_pos / (size_t)INPUT0_SIZE_X;
    const size_t x_input = yx_pos % (size_t)INPUT0_SIZE_X;
#elif INPUT0_DIMS == 5
    const size_t w_input = 0;
    const size_t zyx_pos = fwzyx_pos % spatial_size;
    const size_t z_input = zyx_pos / ((size_t)INPUT0_SIZE_X * (size_t)INPUT0_SIZE_Y);
    const size_t yx_pos = zyx_pos % ((size_t)INPUT0_SIZE_X * (size_t)INPUT0_SIZE_Y);
    const size_t y_input = yx_pos / (size_t)INPUT0_SIZE_X;
    const size_t x_input = yx_pos % (size_t)INPUT0_SIZE_X;
#elif INPUT0_DIMS == 6
    const size_t wzyx_pos = fwzyx_pos % spatial_size;
    const size_t w_input = wzyx_pos / ((size_t)INPUT0_SIZE_Z * (size_t)INPUT0_SIZE_Y * (size_t)INPUT0_SIZE_X);
    const size_t zyx_pos = wzyx_pos % ((size_t)INPUT0_SIZE_Z * (size_t)INPUT0_SIZE_Y * (size_t)INPUT0_SIZE_X);
    const size_t z_input = zyx_pos / ((size_t)INPUT0_SIZE_Y * (size_t)INPUT0_SIZE_X);
    const size_t yx_pos = zyx_pos % ((size_t)INPUT0_SIZE_Y * (size_t)INPUT0_SIZE_X);
    const size_t y_input = yx_pos / (size_t)INPUT0_SIZE_X;
    const size_t x_input = yx_pos % (size_t)INPUT0_SIZE_X;
#endif

    const size_t input_index = (size_t)INPUT0_OFFSET +
        b_input * (size_t)INPUT0_BATCH_PITCH +
        f_input * (size_t)INPUT0_FEATURE_PITCH +
        w_input * (size_t)INPUT0_W_PITCH +
        z_input * (size_t)INPUT0_Z_PITCH +
        y_input * (size_t)INPUT0_Y_PITCH +
        x_input * (size_t)INPUT0_X_PITCH;

#if OUTPUT_DIMS == 4
    const uint y = spatial / OUTPUT_SIZE_X;
    const uint x = spatial % OUTPUT_SIZE_X;
    const size_t output_index = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)y, (size_t)x);
#elif OUTPUT_DIMS == 5
    const uint yx = spatial % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint z = spatial / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
    const size_t output_index = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)z, (size_t)y, (size_t)x);
#elif OUTPUT_DIMS == 6
    const uint zyx = spatial % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint w = spatial / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint z = zyx / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint yx = zyx % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
    const size_t output_index = OUTPUT_GET_INDEX((size_t)batch, (size_t)feature, (size_t)w, (size_t)z, (size_t)y, (size_t)x);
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
    const uint y = spatial / OUTPUT_SIZE_X;
    const uint x = spatial % OUTPUT_SIZE_X;
#elif OUTPUT_DIMS == 5
    const uint w = 0;
    const uint yx = spatial % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint z = spatial / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
#elif OUTPUT_DIMS == 6
    const uint zyx = spatial % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint w = spatial / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z);
    const uint z = zyx / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint yx = zyx % (OUTPUT_SIZE_X * OUTPUT_SIZE_Y);
    const uint y = yx / OUTPUT_SIZE_X;
    const uint x = yx % OUTPUT_SIZE_X;
#endif

#if SHRINK_MODE
    const uint in_indices[] = {INPUT_INDICES_ORDER};
    const size_t input_index = (size_t)INPUT0_OFFSET +
        (size_t)(slice_begin_batch + (int)in_indices[0] * slice_steps_batch) * (size_t)INPUT0_BATCH_PITCH +
        (size_t)(slice_begin_feature + (int)in_indices[1] * slice_steps_feature) * (size_t)INPUT0_FEATURE_PITCH +
    #if INPUT0_DIMS == 6
        (size_t)(slice_begin_w + (int)in_indices[2] * slice_steps_w) * (size_t)INPUT0_W_PITCH +
        (size_t)(slice_begin_z + (int)in_indices[3] * slice_steps_z) * (size_t)INPUT0_Z_PITCH +
        (size_t)(slice_begin_y + (int)in_indices[4] * slice_steps_y) * (size_t)INPUT0_Y_PITCH +
        (size_t)(slice_begin_x + (int)in_indices[5] * slice_steps_x) * (size_t)INPUT0_X_PITCH;
    #elif INPUT0_DIMS == 5
        (size_t)(slice_begin_z + (int)in_indices[2] * slice_steps_z) * (size_t)INPUT0_Z_PITCH +
        (size_t)(slice_begin_y + (int)in_indices[3] * slice_steps_y) * (size_t)INPUT0_Y_PITCH +
        (size_t)(slice_begin_x + (int)in_indices[4] * slice_steps_x) * (size_t)INPUT0_X_PITCH;
    #else
        (size_t)(slice_begin_y + (int)in_indices[2] * slice_steps_y) * (size_t)INPUT0_Y_PITCH +
        (size_t)(slice_begin_x + (int)in_indices[3] * slice_steps_x) * (size_t)INPUT0_X_PITCH;
    #endif
#else // SHRINK_MODE
    const size_t input_index = (size_t)INPUT0_OFFSET +
            (size_t)(slice_begin_batch + (int)batch * slice_steps_batch) * (size_t)INPUT0_BATCH_PITCH +
            (size_t)(slice_begin_feature + (int)feature * slice_steps_feature) * (size_t)INPUT0_FEATURE_PITCH +
    #if INPUT0_DIMS == 6
            (size_t)(slice_begin_w + (int)w * slice_steps_w) * (size_t)INPUT0_W_PITCH +
            (size_t)(slice_begin_z + (int)z * slice_steps_z) * (size_t)INPUT0_Z_PITCH +
            (size_t)(slice_begin_y + (int)y * slice_steps_y) * (size_t)INPUT0_Y_PITCH +
            (size_t)(slice_begin_x + (int)x * slice_steps_x) * (size_t)INPUT0_X_PITCH;
    #elif INPUT0_DIMS == 5
            (size_t)(slice_begin_z + (int)z * slice_steps_z) * (size_t)INPUT0_Z_PITCH +
            (size_t)(slice_begin_y + (int)y * slice_steps_y) * (size_t)INPUT0_Y_PITCH +
            (size_t)(slice_begin_x + (int)x * slice_steps_x) * (size_t)INPUT0_X_PITCH;
    #else
            (size_t)(slice_begin_y + (int)y * slice_steps_y) * (size_t)INPUT0_Y_PITCH +
            (size_t)(slice_begin_x + (int)x * slice_steps_x) * (size_t)INPUT0_X_PITCH;
    #endif
#endif // SHRINK_MODE

    const size_t output_index = (size_t)OUTPUT_OFFSET +
            (size_t)batch * (size_t)OUTPUT_BATCH_PITCH +
            (size_t)feature * (size_t)OUTPUT_FEATURE_PITCH +
            (size_t)w * (size_t)OUTPUT_W_PITCH +
            (size_t)z * (size_t)OUTPUT_Z_PITCH +
            (size_t)y * (size_t)OUTPUT_Y_PITCH +
            (size_t)x * (size_t)OUTPUT_X_PITCH;

#if HAS_FUSED_OPS
    INPUT0_TYPE input_data = input[input_index];
    FUSED_OPS;
    output[output_index] = FUSED_OPS_RESULT;
#else
    output[output_index] = TO_OUTPUT_TYPE(ACTIVATION(DECODE_INPUT0_COMPUTE_TYPE(input[input_index]), ACTIVATION_PARAMS));
#endif
#endif // NEW_AXIS_MODE
}
