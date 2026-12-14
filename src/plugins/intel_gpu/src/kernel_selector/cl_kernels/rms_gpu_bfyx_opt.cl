// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/fetch_utils.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/bf16_utils.cl"

// Check alignment restrictions for using block writes on output.
#define USE_BLOCK_WRITE (((OUTPUT_TYPE_SIZE * OUTPUT_FEATURE_PITCH) & 0xF) == 0)

#if HAS_DYNAMIC_QUANTIZE
#include "include/dynamic_quantize_utils.cl"
#define NORMALIZED_TYPE float
#define TO_NORMALIZED_TYPE(x) convert_float(x)
#else
#define NORMALIZED_TYPE OUTPUT_TYPE
#define TO_NORMALIZED_TYPE(x) TO_OUTPUT_TYPE(x)
#endif

// gamma may have a different data type than the input
#define TO_GAMMA_ACC_TYPE(v) CAT(convert_, ACCUMULATOR_TYPE)(DECODE_INPUT1_COMPUTE_TYPE(v))
#define TO_GAMMA_ACC_VEC(v, vec_size) CAT(convert_, MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, vec_size))(DECODE_INPUT1_COMPUTE_VECTOR_TYPE(v, vec_size))
#if SUBGROUP_BLOCK_SIZE == 1
#define BLOCK_READ(ptr, offset) DT_INPUT_BLOCK_READ(ptr, offset)
#define GAMMA_BLOCK_READ(ptr, offset) BLOCK_READN(INPUT1_TYPE, 1, ptr, offset)
#define TO_GAMMA_ACC(x) TO_GAMMA_ACC_TYPE(x)
#define BLOCK_WRITE(ptr, offset, val) DT_OUTPUT_BLOCK_WRITE(ptr, offset, val)
#define ACC_TYPE ACCUMULATOR_TYPE
#define TO_ACC_TYPE(x) TO_ACCUMULATOR_TYPE(x)
#define NORMALIZED_VEC_TYPE NORMALIZED_TYPE
#else
#define BLOCK_READ(ptr, offset) CAT(DT_INPUT_BLOCK_READ, SUBGROUP_BLOCK_SIZE)(ptr, offset)
#define GAMMA_BLOCK_READ(ptr, offset) BLOCK_READN(INPUT1_TYPE, SUBGROUP_BLOCK_SIZE, ptr, offset)
#define TO_GAMMA_ACC(x) CAT(convert_, ACC_TYPE)(DECODE_INPUT1_COMPUTE_VECTOR_TYPE(x, SUBGROUP_BLOCK_SIZE))
#define BLOCK_WRITE(ptr, offset, val) CAT(DT_OUTPUT_BLOCK_WRITE, SUBGROUP_BLOCK_SIZE)(ptr, offset, val)
#define ACC_TYPE MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, SUBGROUP_BLOCK_SIZE)
#define TO_ACC_TYPE(x) TO_ACCUMULATOR_VECTOR_TYPE(x, SUBGROUP_BLOCK_SIZE)
#define NORMALIZED_VEC_TYPE MAKE_VECTOR_TYPE(NORMALIZED_TYPE, SUBGROUP_BLOCK_SIZE)
#endif

#if IS_STATIC_DATA_SIZE
#define RMS_OUTER_LOOP unroll_for
#else
#define RMS_OUTER_LOOP for
#endif

REQD_SUB_GROUP_SIZE(SUB_GROUP_SIZE)
KERNEL(rms_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
#if ELEMENTWISE_AFFINE
    const __global INPUT1_TYPE* gamma,
#endif
    __global OUTPUT_TYPE* output
    #if HAS_DYNAMIC_QUANTIZE
        , __global OUTPUT1_TYPE* scale
    #endif
    #if HAS_FUSED_OPS_DECLS
        , FUSED_OPS_DECLS
    #endif
)
{
    const uint data_idx = get_global_id(1);
    const uint in_data_idx = get_global_id(0);
    const uint workers_per_data = LWS;
    const uint data_size = DATA_SIZE;
    const uint items_num = data_size / workers_per_data;
    const uint leftovers = data_size % workers_per_data;

    #if RMS_FEATURE_AXIS
        uint spatial_idx = data_idx;
        const uint x_idx = spatial_idx % INPUT0_SIZE_X;
        spatial_idx /= INPUT0_SIZE_X;
        const uint y_idx = spatial_idx % INPUT0_SIZE_Y;
        spatial_idx /= INPUT0_SIZE_Y;
        const uint z_idx = spatial_idx % INPUT0_SIZE_Z;
        const uint b_idx = spatial_idx / INPUT0_SIZE_Z;
    #elif HAS_PADDING
        uint b_idx = 0;
        uint f_idx = 0;
        uint z_idx = 0;
        uint y_idx = 0;
        uint x_idx = 0;
        #if INPUT_RANK == 2
            b_idx = (data_idx);
        #elif INPUT_RANK == 3
            f_idx = (data_idx % (INPUT0_FEATURE_NUM));
            b_idx = (data_idx / (INPUT0_FEATURE_NUM));
        #else
            y_idx = (data_idx % (INPUT0_SIZE_Y));
            z_idx = (data_idx / (INPUT0_SIZE_Y)) % INPUT0_SIZE_Z;
            f_idx = (data_idx / (INPUT0_SIZE_Y * INPUT0_SIZE_Z)) % INPUT0_FEATURE_NUM;
            b_idx = (data_idx / (INPUT0_SIZE_Y * INPUT0_SIZE_Z * INPUT0_FEATURE_NUM)) % INPUT0_BATCH_NUM;
        #endif

        const uint input_data_offset = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
    #elif !RMS_FEATURE_AXIS
        const uint input_data_offset = data_idx * data_size;
    #endif

#if !RMS_FEATURE_AXIS
    #if HAS_OUTPUT_PADDING
        uint out_b_idx = 0;
        uint out_f_idx = 0;
        uint out_z_idx = 0;
        uint out_y_idx = 0;
        #if INPUT_RANK == 2
            out_b_idx = data_idx;
        #elif INPUT_RANK == 3
            out_f_idx = data_idx % OUTPUT_FEATURE_NUM;
            out_b_idx = data_idx / OUTPUT_FEATURE_NUM;
        #else
            out_y_idx = data_idx % OUTPUT_SIZE_Y;
            out_z_idx = (data_idx / OUTPUT_SIZE_Y) % OUTPUT_SIZE_Z;
            out_f_idx = (data_idx / (OUTPUT_SIZE_Y * OUTPUT_SIZE_Z)) % OUTPUT_FEATURE_NUM;
            out_b_idx = (data_idx / (OUTPUT_SIZE_Y * OUTPUT_SIZE_Z * OUTPUT_FEATURE_NUM)) % OUTPUT_BATCH_NUM;
        #endif
        const uint output_data_offset = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR out_b_idx, out_f_idx, 0, out_z_idx, out_y_idx, 0);
    #else
        const uint output_data_offset = data_idx * data_size;
    #endif
#endif

    const uint sglid = get_sub_group_local_id();
    const uint sgid = get_sub_group_id();
    const uint subgroup_offset = sgid * SUB_GROUP_SIZE * items_num;

    ACCUMULATOR_TYPE data[STACK_SIZE];
    ACCUMULATOR_TYPE rms = ACCUMULATOR_VAL_ZERO;

    __local ACCUMULATOR_TYPE slm_buf[SLM_SIZE];

#if !IS_STATIC_DATA_SIZE
    const bool cache_in_regs = (items_num + (leftovers > 0 ? 1u : 0u)) <= STACK_SIZE;
#endif

    uint i = 0;
#if !RMS_FEATURE_AXIS
    #if HAS_DYNAMIC_QUANTIZE
    if (workers_per_data > SUB_GROUP_SIZE)
    {
        for (; i < items_num - (items_num % SUBGROUP_BLOCK_SIZE); i += SUBGROUP_BLOCK_SIZE)
        {
            ACC_TYPE vec_tmp = TO_ACC_TYPE(BLOCK_READ(input, input_data_offset + subgroup_offset + i * get_sub_group_size()));
#if SUBGROUP_BLOCK_SIZE == 1
            rms = fma(vec_tmp, vec_tmp, rms);
            data[i] = vec_tmp;
#else
            unroll_for (int j = 0; j < SUBGROUP_BLOCK_SIZE; j++)
            {
                ACCUMULATOR_TYPE tmp = vec_tmp[j];
                rms = fma(tmp, tmp, rms);
                data[i + j] = tmp;
            }
#endif
        }
    }
    #else // !HAS_DYNAMIC_QUANTIZE: cascaded multi-width subgroup block reads (8 -> 4 -> 2 -> 1)
    const bool can_block_read = (workers_per_data >= SUB_GROUP_SIZE) && (((INPUT0_TYPE_SIZE * input_data_offset) & 0x3) == 0);
    if (can_block_read)
    {
        #if IS_STATIC_DATA_SIZE
            #define RMS_STORE_CACHE(idx, val) data[(idx)] = (val)
        #else
            #define RMS_STORE_CACHE(idx, val) do { if (cache_in_regs) data[(idx)] = (val); } while (0)
        #endif

        RMS_OUTER_LOOP (; i + 8 <= items_num; i += 8)
        {
            MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) vec_tmp =
                TO_ACCUMULATOR_VECTOR_TYPE(DT_INPUT_BLOCK_READ8(input, input_data_offset + subgroup_offset + i * SUB_GROUP_SIZE), 8);
            unroll_for (uint j = 0; j < 8; j++)
            {
                ACCUMULATOR_TYPE tmp = vec_tmp[j];
                rms = fma(tmp, tmp, rms);
                RMS_STORE_CACHE(i + j, tmp);
            }
        }
        if (i + 4 <= items_num)
        {
            MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 4) vec_tmp =
                TO_ACCUMULATOR_VECTOR_TYPE(DT_INPUT_BLOCK_READ4(input, input_data_offset + subgroup_offset + i * SUB_GROUP_SIZE), 4);
            unroll_for (uint j = 0; j < 4; j++)
            {
                ACCUMULATOR_TYPE tmp = vec_tmp[j];
                rms = fma(tmp, tmp, rms);
                RMS_STORE_CACHE(i + j, tmp);
            }
            i += 4;
        }
        if (i + 2 <= items_num)
        {
            MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 2) vec_tmp =
                TO_ACCUMULATOR_VECTOR_TYPE(DT_INPUT_BLOCK_READ2(input, input_data_offset + subgroup_offset + i * SUB_GROUP_SIZE), 2);
            unroll_for (uint j = 0; j < 2; j++)
            {
                ACCUMULATOR_TYPE tmp = vec_tmp[j];
                rms = fma(tmp, tmp, rms);
                RMS_STORE_CACHE(i + j, tmp);
            }
            i += 2;
        }
        if (i + 1 <= items_num)
        {
            ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(DT_INPUT_BLOCK_READ(input, input_data_offset + subgroup_offset + i * SUB_GROUP_SIZE));
            rms = fma(tmp, tmp, rms);
            RMS_STORE_CACHE(i, tmp);
            i += 1;
        }
        #undef RMS_STORE_CACHE
    }
    #endif // HAS_DYNAMIC_QUANTIZE
#endif // !RMS_FEATURE_AXIS

    for (; i < items_num; i++)
    {
    #if RMS_FEATURE_AXIS
        const uint f_idx = subgroup_offset + sglid + i * get_sub_group_size();
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[input_idx]);
    #else
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[input_data_offset + subgroup_offset + sglid + i * get_sub_group_size()]);
    #endif
        rms = fma(tmp, tmp, rms);
    #if IS_STATIC_DATA_SIZE
        data[i] = tmp;
    #else
        if (cache_in_regs)
            data[i] = tmp;
    #endif
    }

    if (in_data_idx < leftovers)
    {
#if RMS_FEATURE_AXIS
        const uint f_idx = workers_per_data * items_num + in_data_idx;
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[input_idx]);
#else
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[input_data_offset + workers_per_data * items_num + in_data_idx]);
#endif
        rms = fma(tmp, tmp, rms);
    #if IS_STATIC_DATA_SIZE
        data[items_num] = tmp;
    #else
        if (cache_in_regs)
            data[items_num] = tmp;
    #endif
    }

    rms = sub_group_reduce_add(rms);

    const uint num_sub_groups = get_num_sub_groups();
    if (workers_per_data == SUB_GROUP_SIZE) {
        rms = rsqrt(rms / data_size + EPSILON);
    } else if (workers_per_data < SUB_GROUP_SIZE) {
        if (sglid == 0) {
            slm_buf[0] = rsqrt(rms / data_size + EPSILON);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        rms = slm_buf[0];
    } else {
        if (sglid == 0) {
            slm_buf[sgid] = rms;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sgid == 0) {
            ACCUMULATOR_TYPE sg_sum = ACCUMULATOR_VAL_ZERO;
            for (uint idx = sglid; idx < num_sub_groups; idx += SUB_GROUP_SIZE) {
                sg_sum += slm_buf[idx];
            }
            sg_sum = sub_group_reduce_add(sg_sum);
            if (sglid == 0) {
                slm_buf[0] = rsqrt(sg_sum / data_size + EPSILON);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        rms = slm_buf[0];
    }

#if ELEMENTWISE_AFFINE && RMS_GAMMA_IS_SCALAR
    const ACCUMULATOR_TYPE gamma_scalar = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET]);
#endif

    #if HAS_FUSED_OPS && !RMS_FEATURE_AXIS
        uint b, f, z, y, x;
        #if INPUT_RANK == 1
            f = z = y = x = 1;
        #elif INPUT_RANK == 2
            z = y = x = 1;
            b = data_idx;
        #elif INPUT_RANK == 3
            x = 1;
            f = data_idx % OUTPUT_FEATURE_NUM;
            b = data_idx / OUTPUT_FEATURE_NUM;
        #else
            x = data_idx;
            y = x % OUTPUT_SIZE_Y;      x = x / OUTPUT_SIZE_Y;
            z = x % OUTPUT_SIZE_Z;      x = x / OUTPUT_SIZE_Z;
            f = x % OUTPUT_FEATURE_NUM; x = x / OUTPUT_FEATURE_NUM;
            b = x % OUTPUT_BATCH_NUM;   x = x / OUTPUT_BATCH_NUM;
        #endif
    #endif

    i = 0;
#if !RMS_FEATURE_AXIS
    #if HAS_DYNAMIC_QUANTIZE
    if ((workers_per_data > SUB_GROUP_SIZE) && USE_BLOCK_WRITE)
    {
        for (; i < items_num - (items_num % SUBGROUP_BLOCK_SIZE); i += SUBGROUP_BLOCK_SIZE)
        {
#if ELEMENTWISE_AFFINE
#if !RMS_GAMMA_IS_SCALAR
            ACC_TYPE vec_gamma = TO_GAMMA_ACC(GAMMA_BLOCK_READ(gamma, subgroup_offset + i * get_sub_group_size()));
#endif
#endif
            NORMALIZED_VEC_TYPE vec_tmp;
            #if HAS_FUSED_OPS
                LAST_DIM = subgroup_offset + i * get_sub_group_size() + sglid;
            #endif
#if SUBGROUP_BLOCK_SIZE == 1
#if ELEMENTWISE_AFFINE
#if RMS_GAMMA_IS_SCALAR
            NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i] * gamma_scalar);
#else
            NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i] * vec_gamma);
#endif
#else
            NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i]);
#endif
            #if HAS_FUSED_OPS
                FUSED_OPS;
                normalized = FUSED_OPS_RESULT;
            #endif
            vec_tmp = normalized;
#else // SUBGROUP_BLOCK_SIZE == 1
#if SUBGROUP_BLOCK_SIZE == 2
#define NUM_SCALES_PER_SUBGROUP 1
#elif SUBGROUP_BLOCK_SIZE == 4
#define NUM_SCALES_PER_SUBGROUP 2
#elif SUBGROUP_BLOCK_SIZE == 8
#define NUM_SCALES_PER_SUBGROUP 4
#endif
            // 32 consecutive elements in tmp[0] && tmp[1] etc, assuming SIMD16
            MAKE_VECTOR_TYPE(NORMALIZED_TYPE, NUM_SCALES_PER_SUBGROUP) max_values = DQ_MAX_SEARCH_INIT_VAL;
            MAKE_VECTOR_TYPE(float, NUM_SCALES_PER_SUBGROUP) tmp_scales;
            unroll_for (int j = 0; j < SUBGROUP_BLOCK_SIZE; j++) {
#if ELEMENTWISE_AFFINE
#if RMS_GAMMA_IS_SCALAR
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] * gamma_scalar);
#else
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] * vec_gamma[j]);
#endif
#else
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j]);
#endif
                #if HAS_FUSED_OPS
                    LAST_DIM = subgroup_offset + sglid + (i + j) * get_sub_group_size();
                    FUSED_OPS;
                    normalized = FUSED_OPS_RESULT;
                #endif
                max_values[j / 2] = fmax(max_values[j / 2], fabs(normalized));
                vec_tmp[j] = normalized;
            }
            unroll_for (int j = 0; j < NUM_SCALES_PER_SUBGROUP; ++j) {
                max_values[j] = sub_group_reduce_max(max_values[j]);
                tmp_scales[j] = DQ_COMPUTE_MXFP_SCALE(max_values[j]);
            }
            if (sglid < NUM_SCALES_PER_SUBGROUP) {
                int scale_output_idx = (output_data_offset + subgroup_offset + i * get_sub_group_size()) / 32 + sglid;
                scale[scale_output_idx] = DQ_COMPUTE_OUTPUT_SCALE(tmp_scales[sglid]);
            }
            unroll_for (int j = 0; j < SUBGROUP_BLOCK_SIZE; j++) {
                vec_tmp[j] *= tmp_scales[j / 2];
            }
            BLOCK_WRITE(output, output_data_offset + subgroup_offset + i * get_sub_group_size(), DQ_CAST_TO_OUTPUT_TYPE_N(SUBGROUP_BLOCK_SIZE, vec_tmp));
#endif // SUBGROUP_BLOCK_SIZE == 1
        }
    }
    #else // !HAS_DYNAMIC_QUANTIZE: cascaded multi-width subgroup block writes (8 -> 4 -> 2 -> 1)
    #if ELEMENTWISE_AFFINE && !RMS_GAMMA_IS_SCALAR
    const bool gamma_block_aligned = (((INPUT1_TYPE_SIZE * INPUT1_OFFSET) & 0x3) == 0);
    #else
    const bool gamma_block_aligned = true;
    #endif
    #if IS_STATIC_DATA_SIZE
    const bool can_block_write = (workers_per_data >= SUB_GROUP_SIZE) && (((OUTPUT_TYPE_SIZE * output_data_offset) & 0xF) == 0) && gamma_block_aligned;
    #else
    const bool can_block_write = cache_in_regs && (workers_per_data >= SUB_GROUP_SIZE) && (((OUTPUT_TYPE_SIZE * output_data_offset) & 0xF) == 0) && gamma_block_aligned;
    #endif
    if (can_block_write)
    {
        #define RMS_WRITE_VEC_BODY(VEC_W)                                                                                    \
            do {                                                                                                             \
                MAKE_VECTOR_TYPE(NORMALIZED_TYPE, VEC_W) vec_out;                                                            \
                RMS_LOAD_GAMMA_VEC(VEC_W)                                                                                    \
                unroll_for (uint j = 0; j < (VEC_W); j++) {                                                                  \
                    NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] * RMS_GAMMA_ELEM(j));                  \
                    RMS_APPLY_FUSED_OPS(i + j)                                                                               \
                    vec_out[j] = normalized;                                                                                 \
                }                                                                                                            \
                CAT(DT_OUTPUT_BLOCK_WRITE, VEC_W)(output, output_data_offset + subgroup_offset + i * SUB_GROUP_SIZE, vec_out);\
            } while (0)

        #if ELEMENTWISE_AFFINE
            #if RMS_GAMMA_IS_SCALAR
                #define RMS_LOAD_GAMMA_VEC(VEC_W)
                #define RMS_GAMMA_ELEM(j) gamma_scalar
                #define RMS_GAMMA_SCALAR_ELEM gamma_scalar
            #else
                #define RMS_LOAD_GAMMA_VEC(VEC_W) \
                    MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, VEC_W) vec_gamma = \
                        TO_GAMMA_ACC_VEC(BLOCK_READN(INPUT1_TYPE, VEC_W, gamma, INPUT1_OFFSET + subgroup_offset + i * SUB_GROUP_SIZE), VEC_W);
                #define RMS_GAMMA_ELEM(j) vec_gamma[j]
                #define RMS_GAMMA_SCALAR_ELEM \
                    TO_GAMMA_ACC_TYPE(BLOCK_READN(INPUT1_TYPE, 1, gamma, INPUT1_OFFSET + subgroup_offset + i * SUB_GROUP_SIZE))
            #endif
        #else
            #define RMS_LOAD_GAMMA_VEC(VEC_W)
            #define RMS_GAMMA_ELEM(j) ((ACCUMULATOR_TYPE)1)
            #define RMS_GAMMA_SCALAR_ELEM ((ACCUMULATOR_TYPE)1)
        #endif

        #if HAS_FUSED_OPS
            #define RMS_APPLY_FUSED_OPS(iter_idx)                            \
                LAST_DIM = subgroup_offset + sglid + (iter_idx) * SUB_GROUP_SIZE; \
                FUSED_OPS;                                                   \
                normalized = FUSED_OPS_RESULT;
        #else
            #define RMS_APPLY_FUSED_OPS(iter_idx)
        #endif

        RMS_OUTER_LOOP (; i + 8 <= items_num; i += 8)
        {
            RMS_WRITE_VEC_BODY(8);
        }
        if (i + 4 <= items_num)
        {
            RMS_WRITE_VEC_BODY(4);
            i += 4;
        }
        if (i + 2 <= items_num)
        {
            RMS_WRITE_VEC_BODY(2);
            i += 2;
        }
        if (i + 1 <= items_num)
        {
            NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i] * RMS_GAMMA_SCALAR_ELEM);
            RMS_APPLY_FUSED_OPS(i)
            DT_OUTPUT_BLOCK_WRITE(output, output_data_offset + subgroup_offset + i * SUB_GROUP_SIZE, normalized);
            i += 1;
        }

        #undef RMS_APPLY_FUSED_OPS
        #undef RMS_GAMMA_SCALAR_ELEM
        #undef RMS_GAMMA_ELEM
        #undef RMS_LOAD_GAMMA_VEC
        #undef RMS_WRITE_VEC_BODY
    }
    #endif // HAS_DYNAMIC_QUANTIZE
#endif // !RMS_FEATURE_AXIS

#if HAS_DYNAMIC_QUANTIZE
    int iters_per_scale = 2;
    if (LWS == 8) { // LWS at least 8 with current assumptions
        iters_per_scale = 4;
    }
    NORMALIZED_TYPE cache[4];
    NORMALIZED_TYPE max_value = DQ_MAX_SEARCH_INIT_VAL;
#endif
    for (; i < items_num; i++)
    {
#if RMS_FEATURE_AXIS
        const uint f_idx = subgroup_offset + sglid + i * get_sub_group_size();
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        const uint output_idx = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
#endif
#if IS_STATIC_DATA_SIZE
        const ACCUMULATOR_TYPE cur_data = data[i];
#else
    #if RMS_FEATURE_AXIS
        const ACCUMULATOR_TYPE cur_data = cache_in_regs ? data[i] : TO_ACCUMULATOR_TYPE(input[input_idx]);
    #else
        const ACCUMULATOR_TYPE cur_data = cache_in_regs ? data[i] : TO_ACCUMULATOR_TYPE(input[input_data_offset + subgroup_offset + sglid + i * get_sub_group_size()]);
    #endif
#endif
#if ELEMENTWISE_AFFINE
    #if RMS_GAMMA_IS_SCALAR
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * cur_data * gamma_scalar);
    #else
#if RMS_FEATURE_AXIS
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET + f_idx]);
#else
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET + subgroup_offset + sglid + i * get_sub_group_size()]);
#endif
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * cur_data * temp);
    #endif
#else
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * cur_data);
#endif
        #if HAS_FUSED_OPS
        #if !RMS_FEATURE_AXIS
            LAST_DIM = subgroup_offset + sglid + i * get_sub_group_size();
        #endif
            FUSED_OPS;
            normalized = FUSED_OPS_RESULT;
        #endif
        #if HAS_DYNAMIC_QUANTIZE
            int cache_idx = i % iters_per_scale;
            cache[cache_idx] = normalized;
            max_value = fmax(max_value, fabs(normalized));
            if (cache_idx == iters_per_scale - 1) {
                max_value = sub_group_reduce_max(max_value);
                float scale_value = DQ_COMPUTE_MXFP_SCALE(max_value);
                int i_ = i - iters_per_scale + 1;
                for (int j = 0; j < iters_per_scale; ++j) {
                    OUTPUT_TYPE output_value = DQ_COMPUTE_OUTPUT_VALUE(cache[j], scale_value);
                    #if RMS_FEATURE_AXIS
                        f_idx = subgroup_offset + sglid + (i_ + j) * get_sub_group_size();
                        output_idx = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
                        output[output_idx] = output_value;
                    #else
                        output[output_data_offset + subgroup_offset + sglid + (i_ + j) * get_sub_group_size()] = output_value;
                    #endif
                }
                if (sglid == 0) {
                    #if RMS_FEATURE_AXIS
                        int scale_output_idx = output_idx / 32;
                    #else
                        int scale_output_idx = (output_data_offset + subgroup_offset + i_ * get_sub_group_size()) / 32;
                    #endif
                    scale[scale_output_idx] = DQ_COMPUTE_OUTPUT_SCALE(scale_value);
                }
                max_value = DQ_MAX_SEARCH_INIT_VAL;
            }
        #else
            #if RMS_FEATURE_AXIS
                output[output_idx] = normalized;
            #else
                output[output_data_offset + subgroup_offset + sglid + i * get_sub_group_size()] = normalized;
            #endif
        #endif
    }

    if (in_data_idx < leftovers)
    {
    #if RMS_FEATURE_AXIS
        const uint f_idx = workers_per_data * items_num + in_data_idx;
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        const uint output_idx = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
    #endif
#if IS_STATIC_DATA_SIZE
        const ACCUMULATOR_TYPE cur_leftover = data[items_num];
#else
    #if RMS_FEATURE_AXIS
        const ACCUMULATOR_TYPE cur_leftover = cache_in_regs ? data[items_num] : TO_ACCUMULATOR_TYPE(input[input_idx]);
    #else
        const ACCUMULATOR_TYPE cur_leftover = cache_in_regs ? data[items_num] : TO_ACCUMULATOR_TYPE(input[input_data_offset + workers_per_data * items_num + in_data_idx]);
    #endif
#endif
#if ELEMENTWISE_AFFINE
    #if RMS_GAMMA_IS_SCALAR
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * cur_leftover * gamma_scalar);
    #else
#if RMS_FEATURE_AXIS
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET + f_idx]);
#else
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET + workers_per_data * items_num + in_data_idx]);
#endif
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * cur_leftover * temp);
    #endif
#else
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * cur_leftover);
#endif
        #if HAS_FUSED_OPS
        #if !RMS_FEATURE_AXIS
            LAST_DIM = workers_per_data * items_num + in_data_idx;
        #endif
            FUSED_OPS;
            normalized = FUSED_OPS_RESULT;
        #endif
#if !(HAS_DYNAMIC_QUANTIZE) // DQ never enters this path and causes compilation error because of unsupported cast.
    #if RMS_FEATURE_AXIS
        output[output_idx] = normalized;
    #else
        output[output_data_offset + workers_per_data * items_num + in_data_idx] = normalized;
    #endif
#endif
    }
}
#undef RMS_OUTER_LOOP
#undef USE_BLOCK_WRITE
#undef BLOCK_READ
#undef GAMMA_BLOCK_READ
#undef TO_GAMMA_ACC
#undef TO_GAMMA_ACC_VEC
#undef TO_GAMMA_ACC_TYPE
#undef BLOCK_WRITE
#undef ACC_TYPE
#undef TO_ACC_TYPE
#undef NORMALIZED_VEC_TYPE
#ifdef NUM_SCALES_PER_SUBGROUP
#undef NUM_SCALES_PER_SUBGROUP
#endif
