// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/fetch_utils.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#include "include/batch_headers/bf16_utils.cl"

#ifndef HAS_PADDING
#define HAS_PADDING 0
#endif
#ifndef HAS_OUTPUT_PADDING
#define HAS_OUTPUT_PADDING 0
#endif
#ifndef HAS_DYNAMIC_QUANTIZE
#define HAS_DYNAMIC_QUANTIZE 0
#endif
#ifndef DQ_MODE_MXFP8
#define DQ_MODE_MXFP8 0
#endif
#ifndef DQ_MODE_INT8_GS128
#define DQ_MODE_INT8_GS128 0
#endif
#ifndef DQ_MODE_INT8_PER_TOKEN
#define DQ_MODE_INT8_PER_TOKEN 0
#endif
#ifndef DQ_HAS_PRECOMPUTED_REDUCTION
#define DQ_HAS_PRECOMPUTED_REDUCTION 0
#endif
#ifndef DQ_SKIP_THRESHOLD
#define DQ_SKIP_THRESHOLD 0
#endif
#ifndef UNFUSED_OUTPUT_IS_BF16
#define UNFUSED_OUTPUT_IS_BF16 0
#endif
#ifndef OUTPUT1_IS_BF16
#define OUTPUT1_IS_BF16 0
#endif
#ifndef INPUT0_IS_BF16
#define INPUT0_IS_BF16 0
#endif
#ifndef HAS_RESIDUAL_INPUT
#define HAS_RESIDUAL_INPUT 0
#endif
#ifndef EMIT_RESIDUAL_SUM
#define EMIT_RESIDUAL_SUM 0
#endif
#ifndef LWS_IS_STATIC
#define LWS_IS_STATIC 0
#endif

#define STATIC_SINGLE_SUBGROUP 0
#define STATIC_NO_LEFTOVERS 0
#define STATIC_CAN_BLOCK_READ 0
#define STATIC_CAN_BLOCK_WRITE 0
#define STATIC_SKIP_SCALAR_READ 0
#define STATIC_SKIP_SCALAR_WRITE 0
#define PREFETCH_GAMMA_GS128_1 0
#define PREFETCH_GAMMA_GS128_2 0

#if LWS_IS_STATIC
#if (LWS <= SUB_GROUP_SIZE)
#undef STATIC_SINGLE_SUBGROUP
#define STATIC_SINGLE_SUBGROUP 1
#endif
#if ((DATA_SIZE % LWS) == 0)
#undef STATIC_NO_LEFTOVERS
#define STATIC_NO_LEFTOVERS 1
#endif
#if !RMS_FEATURE_AXIS && !HAS_PADDING && (LWS >= SUB_GROUP_SIZE) && \
    (!EMIT_RESIDUAL_SUM || (((DATA_SIZE * INPUT0_TYPE_SIZE) & 0xF) == 0)) && \
    (INPUT_RANK == 1 || (((DATA_SIZE * INPUT0_TYPE_SIZE) & 0xF) == 0) || \
     ((LWS > SUB_GROUP_SIZE) && (((DATA_SIZE * INPUT0_TYPE_SIZE) & 0x3) == 0)))
#undef STATIC_CAN_BLOCK_READ
#define STATIC_CAN_BLOCK_READ 1
#if !DQ_MODE_MXFP8 && (((DATA_SIZE / LWS) & 1) == 0)
#undef STATIC_SKIP_SCALAR_READ
#define STATIC_SKIP_SCALAR_READ 1
#endif
#if !HAS_OUTPUT_PADDING && (INPUT_RANK == 1 || (((DATA_SIZE * OUTPUT_TYPE_SIZE) & 0xF) == 0))
#undef STATIC_CAN_BLOCK_WRITE
#define STATIC_CAN_BLOCK_WRITE 1
#if (DQ_MODE_INT8_GS128 || DQ_MODE_INT8_PER_TOKEN)
#if (((DATA_SIZE / LWS) % 8) == 0)
#undef STATIC_SKIP_SCALAR_WRITE
#define STATIC_SKIP_SCALAR_WRITE 1
#endif
#elif !DQ_MODE_MXFP8
#if (((DATA_SIZE / LWS) & 1) == 0)
#undef STATIC_SKIP_SCALAR_WRITE
#define STATIC_SKIP_SCALAR_WRITE 1
#endif
#endif
#endif
#endif
#if !STATIC_SINGLE_SUBGROUP && STATIC_CAN_BLOCK_WRITE && DQ_MODE_INT8_GS128 && ELEMENTWISE_AFFINE && !RMS_GAMMA_IS_SCALAR
#if ((DATA_SIZE / LWS) == 8)
#undef PREFETCH_GAMMA_GS128_1
#define PREFETCH_GAMMA_GS128_1 1
#elif ((DATA_SIZE / LWS) == 16)
#undef PREFETCH_GAMMA_GS128_2
#define PREFETCH_GAMMA_GS128_2 1
#endif
#endif
#endif

// Check alignment restrictions for using block writes on output (kept for MXFP8 compatibility).
#define USE_BLOCK_WRITE (((OUTPUT_TYPE_SIZE * OUTPUT_FEATURE_PITCH) & 0xF) == 0)

#if DQ_MODE_MXFP8
#include "include/dynamic_quantize_utils.cl"
#endif

#if HAS_DYNAMIC_QUANTIZE
#define NORMALIZED_TYPE float
#define TO_NORMALIZED_TYPE(x) convert_float(x)
#else
#define NORMALIZED_TYPE OUTPUT_TYPE
#define TO_NORMALIZED_TYPE(x) TO_OUTPUT_TYPE(x)
#endif

// gamma may have a different data type than the input
#define TO_GAMMA_ACC_TYPE(v) CAT(convert_, ACCUMULATOR_TYPE)(DECODE_INPUT1_COMPUTE_TYPE(v))

#define RMS_INPUT_BLOCK_READ_N(N, ptr, offset) CAT(DT_INPUT_BLOCK_READ, N)(ptr, offset)
#define RMS_GAMMA_BLOCK_READ_N(N, ptr, offset) BLOCK_READN(INPUT1_TYPE, N, ptr, offset)
#define RMS_TO_GAMMA_ACC_N(N, x) CAT(convert_, MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, N))(DECODE_INPUT1_COMPUTE_VECTOR_TYPE(x, N))
#define RMS_TO_ACC_N(N, x) TO_ACCUMULATOR_VECTOR_TYPE(x, N)
#define RMS_FROM_ACC_N(N, x) TO_INPUT0_VECTOR_TYPE(x, N)
#define RMS_OUTPUT_BLOCK_WRITE_N(N, ptr, offset, val) CAT(DT_OUTPUT_BLOCK_WRITE, N)(ptr, offset, val)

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

#if ELEMENTWISE_AFFINE
#if RMS_GAMMA_IS_SCALAR
#define RMS_LOAD_GAMMA_N(N)
#define RMS_LOAD_GAMMA_GS128_8
#define RMS_MUL_GAMMA_ELEM * gamma_scalar
#else
#define RMS_LOAD_GAMMA_N(N) \
    MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, N) vec_gamma = \
        RMS_TO_GAMMA_ACC_N(N, RMS_GAMMA_BLOCK_READ_N(N, gamma, subgroup_offset + i * SUB_GROUP_SIZE));
#if PREFETCH_GAMMA_GS128_1
#define RMS_LOAD_GAMMA_GS128_8 \
    MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) vec_gamma = RMS_TO_GAMMA_ACC_N(8, prefetched_gamma0);
#elif PREFETCH_GAMMA_GS128_2
#define RMS_LOAD_GAMMA_GS128_8 \
    MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, 8) vec_gamma = \
        RMS_TO_GAMMA_ACC_N(8, ((i == 0) ? prefetched_gamma0 : prefetched_gamma1));
#else
#define RMS_LOAD_GAMMA_GS128_8 RMS_LOAD_GAMMA_N(8)
#endif
#define RMS_MUL_GAMMA_ELEM * vec_gamma[j]
#endif
#else
#define RMS_LOAD_GAMMA_N(N)
#define RMS_LOAD_GAMMA_GS128_8
#define RMS_MUL_GAMMA_ELEM
#endif

#if HAS_FUSED_OPS && !RMS_FEATURE_AXIS
#define RMS_APPLY_FUSED_OPS \
    LAST_DIM = subgroup_offset + get_sub_group_local_id() + (i + j) * SUB_GROUP_SIZE; \
    FUSED_OPS; \
    normalized = FUSED_OPS_RESULT;
#else
#define RMS_APPLY_FUSED_OPS
#endif

#if HAS_RESIDUAL_INPUT
#if EMIT_RESIDUAL_SUM
#define RMS_READ_BLOCK_N(N)                                                                                     \
    do {                                                                                                        \
        const uint _in_sub_off = subgroup_offset + i * SUB_GROUP_SIZE;                                          \
        const uint _base_off = input_data_offset + _in_sub_off;                                                 \
        MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, N) vec_tmp =                                                         \
            RMS_TO_ACC_N(N, RMS_INPUT_BLOCK_READ_N(N, input, _base_off)) +                                      \
            RMS_TO_ACC_N(N, RMS_INPUT_BLOCK_READ_N(N, residual, residual_data_offset + _in_sub_off));           \
        BLOCK_WRITEN(INPUT0_TYPE, N, residual_sum_out, _base_off, RMS_FROM_ACC_N(N, vec_tmp));                  \
        unroll_for (int j = 0; j < (N); j++) {                                                                  \
            ACCUMULATOR_TYPE tmp = vec_tmp[j];                                                                  \
            rms += tmp * tmp;                                                                                   \
            data[i + j] = tmp;                                                                                  \
        }                                                                                                       \
    } while (0)
#else
#define RMS_READ_BLOCK_N(N)                                                                                     \
    do {                                                                                                        \
        const uint _in_sub_off = subgroup_offset + i * SUB_GROUP_SIZE;                                          \
        MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, N) vec_tmp =                                                         \
            RMS_TO_ACC_N(N, RMS_INPUT_BLOCK_READ_N(N, input, input_data_offset + _in_sub_off)) +                \
            RMS_TO_ACC_N(N, RMS_INPUT_BLOCK_READ_N(N, residual, residual_data_offset + _in_sub_off));           \
        unroll_for (int j = 0; j < (N); j++) {                                                                  \
            ACCUMULATOR_TYPE tmp = vec_tmp[j];                                                                  \
            rms += tmp * tmp;                                                                                   \
            data[i + j] = tmp;                                                                                  \
        }                                                                                                       \
    } while (0)
#endif
#else
#define RMS_READ_BLOCK_N(N)                                                                                     \
    do {                                                                                                        \
        MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, N) vec_tmp =                                                         \
            RMS_TO_ACC_N(N, RMS_INPUT_BLOCK_READ_N(N, input, input_data_offset + subgroup_offset + i * SUB_GROUP_SIZE)); \
        unroll_for (int j = 0; j < (N); j++) {                                                                  \
            ACCUMULATOR_TYPE tmp = vec_tmp[j];                                                                  \
            rms += tmp * tmp;                                                                                   \
            data[i + j] = tmp;                                                                                  \
        }                                                                                                       \
    } while (0)
#endif

#define RMS_WRITE_BLOCK_N(N)                                                                                    \
    do {                                                                                                        \
        MAKE_VECTOR_TYPE(NORMALIZED_TYPE, N) vec_tmp;                                                           \
        RMS_LOAD_GAMMA_N(N)                                                                                     \
        unroll_for (int j = 0; j < (N); j++) {                                                                  \
            NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] RMS_MUL_GAMMA_ELEM);              \
            RMS_APPLY_FUSED_OPS                                                                                 \
            vec_tmp[j] = normalized;                                                                            \
        }                                                                                                       \
        RMS_OUTPUT_BLOCK_WRITE_N(N, output, output_data_offset + subgroup_offset + i * SUB_GROUP_SIZE, vec_tmp); \
    } while (0)

#if LWS_IS_STATIC
__attribute__((reqd_work_group_size(LWS, 1, 1)))
#endif
REQD_SUB_GROUP_SIZE(SUB_GROUP_SIZE)
KERNEL(rms_gpu_bfyx_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
#if ELEMENTWISE_AFFINE
    const __global INPUT1_TYPE* gamma,
#endif
#if HAS_RESIDUAL_INPUT
    const __global INPUT0_TYPE* residual,
#endif
    __global OUTPUT_TYPE* output
    #if HAS_DYNAMIC_QUANTIZE
        , __global OUTPUT1_TYPE* scale
        #if DQ_HAS_PRECOMPUTED_REDUCTION
            , __global OUTPUT2_TYPE* precomp_reduction
        #endif
    #endif
    #if EMIT_RESIDUAL_SUM
        , __global INPUT0_TYPE* residual_sum_out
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
        #if HAS_RESIDUAL_INPUT
            const uint res_b = (RESIDUAL_BATCH_NUM == 1) ? 0u : b_idx;
            const uint res_f = (RESIDUAL_FEATURE_NUM == 1) ? 0u : f_idx;
            const uint res_z = (RESIDUAL_SIZE_Z == 1) ? 0u : z_idx;
            const uint res_y = (RESIDUAL_SIZE_Y == 1) ? 0u : y_idx;
            const uint residual_data_offset = RESIDUAL_GET_INDEX(res_b, res_f, res_z, res_y, x_idx);
        #endif
    #elif !RMS_FEATURE_AXIS
        const uint input_data_offset = data_idx * data_size;
        #if HAS_RESIDUAL_INPUT
            uint residual_data_offset = input_data_offset;
            #if INPUT_RANK == 2
                if (RESIDUAL_BATCH_NUM != INPUT0_BATCH_NUM) {
                    residual_data_offset = ((RESIDUAL_BATCH_NUM == 1) ? 0u : data_idx) * data_size;
                }
            #elif INPUT_RANK == 3
                if (RESIDUAL_BATCH_NUM != INPUT0_BATCH_NUM || RESIDUAL_FEATURE_NUM != INPUT0_FEATURE_NUM) {
                    const uint f_i = data_idx % INPUT0_FEATURE_NUM;
                    const uint b_i = data_idx / INPUT0_FEATURE_NUM;
                    const uint rb = (RESIDUAL_BATCH_NUM == 1) ? 0u : b_i;
                    const uint rf = (RESIDUAL_FEATURE_NUM == 1) ? 0u : f_i;
                    residual_data_offset = (rb * RESIDUAL_FEATURE_NUM + rf) * data_size;
                }
            #elif INPUT_RANK >= 4
                if (RESIDUAL_BATCH_NUM != INPUT0_BATCH_NUM || RESIDUAL_FEATURE_NUM != INPUT0_FEATURE_NUM ||
                    RESIDUAL_SIZE_Z != INPUT0_SIZE_Z || RESIDUAL_SIZE_Y != INPUT0_SIZE_Y) {
                    const uint y_i = data_idx % INPUT0_SIZE_Y;
                    const uint z_i = (data_idx / INPUT0_SIZE_Y) % INPUT0_SIZE_Z;
                    const uint f_i = (data_idx / (INPUT0_SIZE_Y * INPUT0_SIZE_Z)) % INPUT0_FEATURE_NUM;
                    const uint b_i = data_idx / (INPUT0_SIZE_Y * INPUT0_SIZE_Z * INPUT0_FEATURE_NUM);
                    const uint rb = (RESIDUAL_BATCH_NUM == 1) ? 0u : b_i;
                    const uint rf = (RESIDUAL_FEATURE_NUM == 1) ? 0u : f_i;
                    const uint rz = (RESIDUAL_SIZE_Z == 1) ? 0u : z_i;
                    const uint ry = (RESIDUAL_SIZE_Y == 1) ? 0u : y_i;
                    residual_data_offset = (((rb * RESIDUAL_FEATURE_NUM + rf) * RESIDUAL_SIZE_Z + rz) * RESIDUAL_SIZE_Y + ry) * data_size;
                }
            #endif
        #endif
    #endif

#if !RMS_FEATURE_AXIS
    const uint output_data_offset = data_idx * data_size;
#endif

    const uint subgroup_offset = get_sub_group_id() * get_sub_group_size() * items_num;

    ACCUMULATOR_TYPE data[STACK_SIZE];
    ACCUMULATOR_TYPE rms = ACCUMULATOR_VAL_ZERO;

#if !STATIC_SINGLE_SUBGROUP
    __local ACCUMULATOR_TYPE slm_buf[SLM_SIZE];
#endif

    uint i = 0;
#if !RMS_FEATURE_AXIS
#if STATIC_CAN_BLOCK_READ
    const bool can_block_read = true;
#else
    const bool can_block_read = !HAS_PADDING && (workers_per_data >= SUB_GROUP_SIZE) &&
        (!EMIT_RESIDUAL_SUM || (((data_size * INPUT0_TYPE_SIZE) & 0xF) == 0)) &&
        (INPUT_RANK == 1 ||
         (((data_size * INPUT0_TYPE_SIZE) & 0xF) == 0) ||
         (workers_per_data > SUB_GROUP_SIZE && (((data_size * INPUT0_TYPE_SIZE) & 0x3) == 0)));
#endif
    if (can_block_read)
    {
#if DQ_MODE_MXFP8
        for (; i < items_num - (items_num % SUBGROUP_BLOCK_SIZE); i += SUBGROUP_BLOCK_SIZE)
        {
            const uint _in_sub_off = subgroup_offset + i * get_sub_group_size();
            const uint _mxfp_off = input_data_offset + _in_sub_off;
            #if HAS_RESIDUAL_INPUT
                ACC_TYPE vec_tmp = TO_ACC_TYPE(BLOCK_READ(input, _mxfp_off)) +
                                   TO_ACC_TYPE(BLOCK_READ(residual, residual_data_offset + _in_sub_off));
                #if EMIT_RESIDUAL_SUM
                BLOCK_WRITEN(INPUT0_TYPE, SUBGROUP_BLOCK_SIZE, residual_sum_out, _mxfp_off, RMS_FROM_ACC_N(SUBGROUP_BLOCK_SIZE, vec_tmp));
                #endif
            #else
                ACC_TYPE vec_tmp = TO_ACC_TYPE(BLOCK_READ(input, _mxfp_off));
            #endif
#if SUBGROUP_BLOCK_SIZE == 1
            rms += vec_tmp * vec_tmp;
            data[i] = vec_tmp;
#else
            unroll_for (int j = 0; j < SUBGROUP_BLOCK_SIZE; j++)
            {
                ACCUMULATOR_TYPE tmp = vec_tmp[j];
                rms += tmp * tmp;
                data[i + j] = tmp;
            }
#endif
        }
#else
        for (; i + 8 <= items_num; i += 8)
        {
            RMS_READ_BLOCK_N(8);
        }
        if (i + 4 <= items_num)
        {
            RMS_READ_BLOCK_N(4);
            i += 4;
        }
        if (i + 2 <= items_num)
        {
            RMS_READ_BLOCK_N(2);
            i += 2;
        }
#endif
    }
#endif

#if !STATIC_SKIP_SCALAR_READ
    for (; i < items_num; i++)
    {
    #if RMS_FEATURE_AXIS
        const uint f_idx = subgroup_offset + get_sub_group_local_id() + i * get_sub_group_size();
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[input_idx]);
    #else
        const uint in_elem_off = subgroup_offset + get_sub_group_local_id() + i * get_sub_group_size();
        const uint elem_off = input_data_offset + in_elem_off;
        #if HAS_RESIDUAL_INPUT
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[elem_off]) + TO_ACCUMULATOR_TYPE(residual[residual_data_offset + in_elem_off]);
        #if EMIT_RESIDUAL_SUM
        residual_sum_out[elem_off] = TO_INPUT0_TYPE(tmp);
        #endif
        #else
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[elem_off]);
        #endif
    #endif
        rms += tmp * tmp;
        data[i] = tmp;
    }
#endif

#if !STATIC_NO_LEFTOVERS
    if (in_data_idx < leftovers)
    {
#if RMS_FEATURE_AXIS
        const uint f_idx = workers_per_data * items_num + in_data_idx;
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[input_idx]);
#else
        const uint in_elem_off = workers_per_data * items_num + in_data_idx;
        const uint elem_off = input_data_offset + in_elem_off;
        #if HAS_RESIDUAL_INPUT
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[elem_off]) + TO_ACCUMULATOR_TYPE(residual[residual_data_offset + in_elem_off]);
        #if EMIT_RESIDUAL_SUM
        residual_sum_out[elem_off] = TO_INPUT0_TYPE(tmp);
        #endif
        #else
        ACCUMULATOR_TYPE tmp = TO_ACCUMULATOR_TYPE(input[elem_off]);
        #endif
#endif
        rms += tmp * tmp;
        data[items_num] = tmp;
    }
#endif

    rms = sub_group_reduce_add(rms);

#if PREFETCH_GAMMA_GS128_1
    const MAKE_VECTOR_TYPE(INPUT1_TYPE, 8) prefetched_gamma0 = RMS_GAMMA_BLOCK_READ_N(8, gamma, subgroup_offset);
#elif PREFETCH_GAMMA_GS128_2
    const MAKE_VECTOR_TYPE(INPUT1_TYPE, 8) prefetched_gamma0 = RMS_GAMMA_BLOCK_READ_N(8, gamma, subgroup_offset);
    const MAKE_VECTOR_TYPE(INPUT1_TYPE, 8) prefetched_gamma1 = RMS_GAMMA_BLOCK_READ_N(8, gamma, subgroup_offset + 8 * SUB_GROUP_SIZE);
#endif

#if STATIC_SINGLE_SUBGROUP
    rms = rsqrt(rms / data_size + EPSILON);
#else
    if (workers_per_data <= SUB_GROUP_SIZE) {
        rms = rsqrt(rms / data_size + EPSILON);
    } else {
        if (get_sub_group_local_id() == 0)
            slm_buf[get_sub_group_id()] = rms;

        barrier(CLK_LOCAL_MEM_FENCE);
        ACCUMULATOR_TYPE sg_sum = ACCUMULATOR_VAL_ZERO;
        for (uint s = get_sub_group_local_id(); s < get_num_sub_groups(); s += SUB_GROUP_SIZE) {
            sg_sum += slm_buf[s];
        }
        sg_sum = sub_group_reduce_add(sg_sum);
        rms = rsqrt(sg_sum / data_size + EPSILON);
    }
#endif

#if ELEMENTWISE_AFFINE && RMS_GAMMA_IS_SCALAR
    const ACCUMULATOR_TYPE gamma_scalar = TO_GAMMA_ACC_TYPE(gamma[0]);
#endif

    #if HAS_FUSED_OPS && !RMS_FEATURE_AXIS
        uint b, f, z, y, x;
        #if INPUT_RANK == 1
            f = z = y = x = 0;
        #elif INPUT_RANK == 2
            z = y = x = 0;
            b = data_idx;
        #elif INPUT_RANK == 3
            z = x = 0;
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
#if STATIC_CAN_BLOCK_WRITE
    const bool can_block_write = true;
#else
    const bool can_block_write = can_block_read && !HAS_OUTPUT_PADDING &&
        (INPUT_RANK == 1 || (((data_size * OUTPUT_TYPE_SIZE) & 0xF) == 0));
#endif
#if DQ_MODE_MXFP8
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
                LAST_DIM = subgroup_offset + i * get_sub_group_size() + get_sub_group_local_id();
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
                    LAST_DIM = subgroup_offset + get_sub_group_local_id() + (i + j) * get_sub_group_size();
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
            if (get_sub_group_local_id() < NUM_SCALES_PER_SUBGROUP) {
                int scale_output_idx = (output_data_offset + subgroup_offset + i * get_sub_group_size()) / 32 + get_sub_group_local_id();
                scale[scale_output_idx] = DQ_COMPUTE_OUTPUT_SCALE(tmp_scales[get_sub_group_local_id()]);
            }
            unroll_for (int j = 0; j < SUBGROUP_BLOCK_SIZE; j++) {
                vec_tmp[j] *= tmp_scales[j / 2];
            }
            BLOCK_WRITE(output, output_data_offset + subgroup_offset + i * get_sub_group_size(), DQ_CAST_TO_OUTPUT_TYPE_N(SUBGROUP_BLOCK_SIZE, vec_tmp));
#endif // SUBGROUP_BLOCK_SIZE == 1
        }
    }
#elif DQ_MODE_INT8_GS128
    #if DQ_SKIP_THRESHOLD > 0
    if (get_global_size(1) <= DQ_SKIP_THRESHOLD) {
        __global ushort* unfused_out = (__global ushort*)output;
        for (; i + 8 <= items_num; i += 8) {
            RMS_LOAD_GAMMA_GS128_8
            float8 norm_vec;
            unroll_for (int j = 0; j < 8; j++) {
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] RMS_MUL_GAMMA_ELEM);
                RMS_APPLY_FUSED_OPS
                norm_vec[j] = normalized;
            }
            const uint base_elem = output_data_offset + subgroup_offset + i * SUB_GROUP_SIZE;
            #if UNFUSED_OUTPUT_IS_BF16
            intel_sub_group_block_write_us8(unfused_out + base_elem, _convert_bfloat168_as_ushort8(norm_vec));
            #else
            intel_sub_group_block_write_us8(unfused_out + base_elem, as_ushort8(convert_half8(norm_vec)));
            #endif
        }
        return;
    }
    #endif
    if (can_block_write)
    {
        for (; i + 8 <= items_num; i += 8)
        {
            RMS_LOAD_GAMMA_GS128_8
            float8 norm_vec;
            float grp_max = (float)0.003h;
            unroll_for (int j = 0; j < 8; j++) {
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] RMS_MUL_GAMMA_ELEM);
                RMS_APPLY_FUSED_OPS
                grp_max = fmax(grp_max, fabs(normalized));
                norm_vec[j] = normalized;
            }
            grp_max = sub_group_reduce_max(grp_max);
            const uint base_elem = output_data_offset + subgroup_offset + i * SUB_GROUP_SIZE;
            #if OUTPUT1_IS_FP && OUTPUT1_TYPE_SIZE == 2 && !OUTPUT1_IS_BF16
            half max_h = fmax(0.003h, convert_half(grp_max));
            half q_scale_h = 127.0h / max_h;
            char8 q_vec = convert_char8_sat_rte(convert_half8(norm_vec) * q_scale_h);
            #else
            const float q_scale = 127.0f / grp_max;
            char8 q_vec = convert_char8_sat_rte(norm_vec * q_scale);
            #endif
            RMS_OUTPUT_BLOCK_WRITE_N(8, output, base_elem, q_vec);
            #if DQ_HAS_PRECOMPUTED_REDUCTION
            int red = (int)q_vec[0] + (int)q_vec[1] + (int)q_vec[2] + (int)q_vec[3] +
                      (int)q_vec[4] + (int)q_vec[5] + (int)q_vec[6] + (int)q_vec[7];
            red = sub_group_reduce_add(red);
            #endif
            if (get_sub_group_local_id() == 0) {
                const uint scale_output_idx = base_elem / 128;
                #if OUTPUT1_IS_FP && OUTPUT1_TYPE_SIZE == 2 && !OUTPUT1_IS_BF16
                scale[scale_output_idx] = 1.0h / q_scale_h;
                #else
                scale[scale_output_idx] = TO_OUTPUT1_TYPE(grp_max / 127.0f);
                #endif
                #if DQ_HAS_PRECOMPUTED_REDUCTION
                precomp_reduction[scale_output_idx] = red;
                #endif
            }
        }
    }
#elif DQ_MODE_INT8_PER_TOKEN
    #if DQ_SKIP_THRESHOLD > 0
    if (get_global_size(1) <= DQ_SKIP_THRESHOLD) {
        __global ushort* unfused_out = (__global ushort*)output;
        for (; i + 8 <= items_num; i += 8) {
            RMS_LOAD_GAMMA_N(8)
            float8 norm_vec;
            unroll_for (int j = 0; j < 8; j++) {
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] RMS_MUL_GAMMA_ELEM);
                RMS_APPLY_FUSED_OPS
                norm_vec[j] = normalized;
            }
            const uint base_elem = output_data_offset + subgroup_offset + i * SUB_GROUP_SIZE;
            #if UNFUSED_OUTPUT_IS_BF16
            intel_sub_group_block_write_us8(unfused_out + base_elem, _convert_bfloat168_as_ushort8(norm_vec));
            #else
            intel_sub_group_block_write_us8(unfused_out + base_elem, as_ushort8(convert_half8(norm_vec)));
            #endif
        }
        return;
    }
    #endif
    if (can_block_write)
    {
        float local_max = (float)0.003h;
        for (; i + 8 <= items_num; i += 8)
        {
            RMS_LOAD_GAMMA_N(8)
            unroll_for (int j = 0; j < 8; j++) {
                NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i + j] RMS_MUL_GAMMA_ELEM);
                RMS_APPLY_FUSED_OPS
                data[i + j] = normalized;
                local_max = fmax(local_max, fabs(normalized));
            }
        }
        float row_max = sub_group_reduce_max(local_max);
#if !STATIC_SINGLE_SUBGROUP
        if (workers_per_data > SUB_GROUP_SIZE) {
            barrier(CLK_LOCAL_MEM_FENCE);
            if (get_sub_group_local_id() == 0) {
                slm_buf[get_sub_group_id()] = row_max;
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            float sg_max = (float)0.003h;
            for (uint s = get_sub_group_local_id(); s < get_num_sub_groups(); s += SUB_GROUP_SIZE) {
                sg_max = fmax(sg_max, slm_buf[s]);
            }
            row_max = sub_group_reduce_max(sg_max);
        }
#endif
        #if OUTPUT1_IS_FP && OUTPUT1_TYPE_SIZE == 2 && !OUTPUT1_IS_BF16
        half max_h = fmax(0.003h, convert_half(row_max));
        half q_scale_h = 127.0h / max_h;
        for (uint k = 0; k + 8 <= items_num; k += 8) {
            float8 norm_vec = (float8)(data[k + 0], data[k + 1], data[k + 2], data[k + 3],
                                       data[k + 4], data[k + 5], data[k + 6], data[k + 7]);
            char8 q_vec = convert_char8_sat_rte(convert_half8(norm_vec) * q_scale_h);
            RMS_OUTPUT_BLOCK_WRITE_N(8, output, output_data_offset + subgroup_offset + k * SUB_GROUP_SIZE, q_vec);
        }
        if (in_data_idx == 0) {
            scale[data_idx] = 1.0h / q_scale_h;
        }
        #else
        const float q_scale = 127.0f / row_max;
        for (uint k = 0; k + 8 <= items_num; k += 8) {
            float8 norm_vec = (float8)(data[k + 0], data[k + 1], data[k + 2], data[k + 3],
                                       data[k + 4], data[k + 5], data[k + 6], data[k + 7]);
            char8 q_vec = convert_char8_sat_rte(norm_vec * q_scale);
            RMS_OUTPUT_BLOCK_WRITE_N(8, output, output_data_offset + subgroup_offset + k * SUB_GROUP_SIZE, q_vec);
        }
        if (in_data_idx == 0) {
            scale[data_idx] = TO_OUTPUT1_TYPE(row_max / 127.0f);
        }
        #endif
    }
#else
    if (can_block_write)
    {
        for (; i + 8 <= items_num; i += 8)
        {
            RMS_WRITE_BLOCK_N(8);
        }
        if (i + 4 <= items_num)
        {
            RMS_WRITE_BLOCK_N(4);
            i += 4;
        }
        if (i + 2 <= items_num)
        {
            RMS_WRITE_BLOCK_N(2);
            i += 2;
        }
    }
#endif
#endif

#if !STATIC_SKIP_SCALAR_WRITE && !DQ_MODE_INT8_GS128 && !DQ_MODE_INT8_PER_TOKEN
#if DQ_MODE_MXFP8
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
        const uint f_idx = subgroup_offset + get_sub_group_local_id() + i * get_sub_group_size();
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        const uint output_idx = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
#endif
#if ELEMENTWISE_AFFINE
    #if RMS_GAMMA_IS_SCALAR
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i] * gamma_scalar);
    #else
#if RMS_FEATURE_AXIS
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET + f_idx]);
#else
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[subgroup_offset + get_sub_group_local_id() + i * get_sub_group_size()]);
#endif
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i] * temp);
    #endif
#else
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[i]);
#endif
        #if HAS_FUSED_OPS
        #if !RMS_FEATURE_AXIS
            LAST_DIM = subgroup_offset + get_sub_group_local_id() + i * get_sub_group_size();
        #endif
            FUSED_OPS;
            normalized = FUSED_OPS_RESULT;
        #endif
        #if DQ_MODE_MXFP8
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
                        f_idx = subgroup_offset + get_sub_group_local_id() + (i_ + j) * get_sub_group_size();
                        output_idx = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
                        output[output_idx] = output_value;
                    #else
                        output[output_data_offset + subgroup_offset + get_sub_group_local_id() + (i_ + j) * get_sub_group_size()] = output_value;
                    #endif
                }
                if (get_sub_group_local_id() == 0) {
                    #if RMS_FEATURE_AXIS
                        int scale_output_idx = output_idx / 32;
                    #else
                        int scale_output_idx = (output_data_offset + subgroup_offset + i_ * get_sub_group_size()) / 32;
                    #endif
                    scale[scale_output_idx] = DQ_COMPUTE_OUTPUT_SCALE(scale_value);
                }
                max_value = DQ_MAX_SEARCH_INIT_VAL;
            }
        #elif !(HAS_DYNAMIC_QUANTIZE)
            #if RMS_FEATURE_AXIS
                output[output_idx] = normalized;
            #else
                output[output_data_offset + subgroup_offset + get_sub_group_local_id() + i * get_sub_group_size()] = normalized;
            #endif
        #endif
    }
#endif

#if !STATIC_NO_LEFTOVERS && !(HAS_DYNAMIC_QUANTIZE)
    if (in_data_idx < leftovers)
    {
    #if RMS_FEATURE_AXIS
        const uint f_idx = workers_per_data * items_num + in_data_idx;
        const uint input_idx = FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
        const uint output_idx = FUNC_CALL(get_output_index)(OPTIONAL_SHAPE_INFO_TENSOR b_idx, f_idx, 0, z_idx, y_idx, x_idx);
    #endif
#if ELEMENTWISE_AFFINE
    #if RMS_GAMMA_IS_SCALAR
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[items_num] * gamma_scalar);
    #else
#if RMS_FEATURE_AXIS
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[INPUT1_OFFSET + f_idx]);
#else
        ACCUMULATOR_TYPE temp = TO_GAMMA_ACC_TYPE(gamma[workers_per_data * items_num + in_data_idx]);
#endif
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[items_num] * temp);
    #endif
#else
        NORMALIZED_TYPE normalized = TO_NORMALIZED_TYPE(rms * data[items_num]);
#endif
        #if HAS_FUSED_OPS
        #if !RMS_FEATURE_AXIS
            LAST_DIM = workers_per_data * items_num + in_data_idx;
        #endif
            FUSED_OPS;
            normalized = FUSED_OPS_RESULT;
        #endif
    #if RMS_FEATURE_AXIS
        output[output_idx] = normalized;
    #else
        output[output_data_offset + workers_per_data * items_num + in_data_idx] = normalized;
    #endif
    }
#endif
}
#undef PREFETCH_GAMMA_GS128_2
#undef PREFETCH_GAMMA_GS128_1
#undef STATIC_SKIP_SCALAR_WRITE
#undef STATIC_SKIP_SCALAR_READ
#undef STATIC_CAN_BLOCK_WRITE
#undef STATIC_CAN_BLOCK_READ
#undef STATIC_NO_LEFTOVERS
#undef STATIC_SINGLE_SUBGROUP
#undef RMS_LOAD_GAMMA_GS128_8
#undef RMS_WRITE_BLOCK_N
#undef RMS_READ_BLOCK_N
#undef RMS_APPLY_FUSED_OPS
#undef RMS_MUL_GAMMA_ELEM
#undef RMS_LOAD_GAMMA_N
#undef RMS_OUTPUT_BLOCK_WRITE_N
#undef RMS_FROM_ACC_N
#undef RMS_TO_ACC_N
#undef RMS_TO_GAMMA_ACC_N
#undef RMS_GAMMA_BLOCK_READ_N
#undef RMS_INPUT_BLOCK_READ_N
#undef USE_BLOCK_WRITE
#undef BLOCK_READ
#undef GAMMA_BLOCK_READ
#undef TO_GAMMA_ACC
#undef TO_GAMMA_ACC_TYPE
#undef BLOCK_WRITE
#undef ACC_TYPE
#undef TO_ACC_TYPE
#undef NORMALIZED_VEC_TYPE
#undef NORMALIZED_TYPE
#undef TO_NORMALIZED_TYPE
#ifdef NUM_SCALES_PER_SUBGROUP
#undef NUM_SCALES_PER_SUBGROUP
#endif
