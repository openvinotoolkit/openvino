// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#define IS_F8 (F8E5M2_OUTPUT || F8E4M3_OUTPUT)
#define IS_F8_F4 (IS_F8 || F4E2M1_OUTPUT)

#ifndef CAN_USE_SG_BLOCK_IO
#define CAN_USE_SG_BLOCK_IO 0
#endif

#if CAN_USE_SG_BLOCK_IO
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"
#define DQ_SG_BLOCK_READ(ptr, offset) CAT(DT_INPUT_BLOCK_READ, VEC_SIZE)(ptr, offset)
#define DQ_SG_BLOCK_WRITE(ptr, offset, val) CAT(DT_OUTPUT_BLOCK_WRITE, VEC_SIZE)(ptr, offset, val)
#endif

#if IS_F8_F4
#include "include/dynamic_quantize_utils.cl"
#endif

#if F4E2M1_OUTPUT
#include "include/f4_utils.cl"
#endif

#if F4E2M1_OUTPUT
#define ELEMENTS_PER_BYTE 2
#else
#define ELEMENTS_PER_BYTE 1
#endif

#if OUTPUT_DIMS != 4 && OUTPUT_DIMS != 2
#error "dynamic_quantize_gpu_opt.cl: Unsupported output dimension"
#endif

#if IS_F8_F4
    #define SCALE_TYPE float
    #if (F4E2M1_OUTPUT)
        #define TO_SCALE_TYPE(x) _convert_float(x)
    #else
        #define TO_SCALE_TYPE(x) convert_float(x)
    #endif
    #define ACT_MIN_VAL 0.000000059604645h // min half dtype val
    #define TO_TYPE_N_(type, n, x) convert_##type##n(x)
    #define TO_TYPE_N_SAT_(type, n, x) _convert_##type##n##_sat(x)
#else
    #define SCALE_TYPE INPUT0_COMPUTE_TYPE
    #define TO_SCALE_TYPE(x) TO_INPUT0_COMPUTE_TYPE(x)
    #define ACT_MIN_VAL 0.003h      // Too small value may generate inf during 127/ACT_MIN_VAL
    #define TO_TYPE_N_(type, n, x) convert_##type##n(x)
    #define TO_TYPE_N_SAT_(type, n, x) convert_##type##n##_sat(x)
#endif

#define VLOAD_N CAT(vload, VEC_SIZE)
#define VSTORE_N CAT(vstore, VEC_SIZE)
#define CONVERT_UCHAR_N CAT(convert_uchar, VEC_SIZE)
#define CONVERT_CHAR_N CAT(convert_char, VEC_SIZE)
#define CONVERT_INT_N CAT(convert_int, VEC_SIZE)
#define TO_TYPE_N(type, n, x) TO_TYPE_N_(type, n, x)
#define TO_TYPE_N_SAT(type, n, x) TO_TYPE_N_SAT_(type, n, x)
#define AS_TYPE_N_(type, n, x) as_##type##n(x)
#define AS_TYPE_N(type, n, x) AS_TYPE_N_(type, n, x)
#define AS_INPUT_TYPE_N(x) AS_TYPE_N(INPUT0_TYPE, VEC_SIZE, x)

#define INPUT_VEC_TYPE MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, VEC_SIZE)

#if F4E2M1_OUTPUT
#if VEC_SIZE == 2
#define VSTORE_F4(vec, off, ptr)  (*((ptr) + (off)) = (vec))
#elif VEC_SIZE == 4
#define VSTORE_F4(vec, off, ptr) vstore2(vec, off, ptr)
#elif VEC_SIZE == 8
#define VSTORE_F4(vec, off, ptr) vstore4(vec, off, ptr)
#elif VEC_SIZE == 16
#define VSTORE_F4(vec, off, ptr) vstore8(vec, off, ptr)
#else
#error "Unsupported VEC_SIZE for F4 packing"
#endif
#endif

#if GENERATE_PRECOMPUTED_REDUCTION
    #define FOR_PRECOMPUTED_REDUCTION(x)  x
#else
    #define FOR_PRECOMPUTED_REDUCTION(x)
#endif

// ***********************************************
#if DYNAMIC_QUANTIZAION_IMPL_MODE == MODE_SMALL_GS
// ***********************************************

#if ASYMMETRIC_QUANTIZATION
#error "UNIMPLMENTED: asymmetric quantization when group size is small"
#endif

REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(dynamic_quantize_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    __global OUTPUT1_TYPE* output_scale
#if GENERATE_PRECOMPUTED_REDUCTION
    , __global OUTPUT2_TYPE* output_precomputed_reduction
#endif
    ) {

#if OUTPUT_DIMS == 2
    const uint b = get_global_id(0);
    const uint f_grp = get_global_id(1);
    const uint input_offset = INPUT0_GET_INDEX(b, f_grp * QUANTIZE_GROUP_SIZE, 0, 0);
    const uint output_offset = (OUTPUT_GET_INDEX(b, f_grp * QUANTIZE_GROUP_SIZE, 0, 0)) / ELEMENTS_PER_BYTE;
#else
    const uint bf = get_global_id(0);
    const uint b = bf / INPUT0_FEATURE_NUM;
    const uint f = bf % INPUT0_FEATURE_NUM;
    const uint y_grp = get_global_id(1);
    const uint input_offset = INPUT0_GET_INDEX(b, f, y_grp * QUANTIZE_GROUP_SIZE, 0);
    const uint output_offset = (OUTPUT_GET_INDEX(b, f, y_grp * QUANTIZE_GROUP_SIZE, 0)) / ELEMENTS_PER_BYTE;

#endif
    const uint quantize_block = QUANTIZE_GROUP_SIZE / 4;
    MAKE_VECTOR_TYPE(INPUT0_COMPUTE_TYPE, 4) input_0[quantize_block];
    MAKE_VECTOR_TYPE(OUTPUT_TYPE, 4) quantized_value[quantize_block];
    INPUT0_COMPUTE_TYPE max[quantize_block];

    unroll_for (uint i = 0 ; i < quantize_block; ++i) {
        input_0[i] = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(vload4(0, &input[input_offset + i * 4]), 4);
        max[i] = fmax(fmax(fabs(input_0[i][0]), fabs(input_0[i][1])), fmax(fabs(input_0[i][2]), fabs(input_0[i][3])));
    }

    INPUT0_COMPUTE_TYPE max_value = fmax((INPUT0_COMPUTE_TYPE)ACT_MIN_VAL, max[0]);
    for (uint i = 1; i < quantize_block; i++) {
        max_value = fmax(max_value, max[i]);
    }

#if IS_MXFP
    #if F4E2M1_OUTPUT // TODO: remove once fp4 rework is done
        SCALE_TYPE quan_scale = (SCALE_TYPE)(exp2(floor(log2(_convert_float(OUTPUT_VAL_MAX) / max_value))));
    #else
        SCALE_TYPE quan_scale = DQ_COMPUTE_MXFP_SCALE(max_value);
    #endif
#else
    SCALE_TYPE quan_scale = TO_SCALE_TYPE(OUTPUT_VAL_MAX) / max_value;
    FOR_PRECOMPUTED_REDUCTION(int precomputed_reduction = 0);
#endif // MXFP

    unroll_for (uint i = 0 ; i < quantize_block; ++i) {
#if F4E2M1_OUTPUT
        quantized_value[i] = TO_TYPE_N_SAT(OUTPUT_TYPE, 4, TO_TYPE_N(float, 4, input_0[i]) * (MAKE_VECTOR_TYPE(float, 4))quan_scale);
        vstore2(quantized_value[i].data, 0, (uchar*)(&output[output_offset + i * 2]));
#elif IS_F8
        quantized_value[i] = DQ_COMPUTE_OUTPUT_VALUE_N(4, input_0[i], quan_scale);
        vstore4(quantized_value[i], 0, &output[output_offset + i * 4]);
#else
        quantized_value[i] = convert_char4_rte(input_0[i] * (MAKE_VECTOR_TYPE(SCALE_TYPE, 4))quan_scale);
        FOR_PRECOMPUTED_REDUCTION(precomputed_reduction += quantized_value[i][0] + quantized_value[i][1] + quantized_value[i][2] + quantized_value[i][3]);
        vstore4(quantized_value[i], 0, &output[output_offset + i * 4]);
#endif // IS_F8
    }

#if OUTPUT_DIMS == 2
    const uint output_idx = OUTPUT1_GET_INDEX(b, f_grp, 0, 0);
#else
    const uint output_idx = OUTPUT1_GET_INDEX(b, f, y_grp, 0);
#endif
    output_scale[output_idx] = TO_OUTPUT1_TYPE(1.0f / quan_scale);

    FOR_PRECOMPUTED_REDUCTION(output_precomputed_reduction[output_idx] = precomputed_reduction);
}

// ***********************************************
#elif DYNAMIC_QUANTIZAION_IMPL_MODE == MODE_LARGE_GS
// ***********************************************

#if ASYMMETRIC_QUANTIZATION != 0 && GENERATE_PRECOMPUTED_REDUCTION != 0
#error "UNIMPLMENTED: asymmetric quantization with precomputed_reduction generation"
#endif

REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(dynamic_quantize_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    __global OUTPUT1_TYPE* output_scale
#if ASYMMETRIC_QUANTIZATION
    , __global OUTPUT2_TYPE* output_zp
#endif
#if GENERATE_PRECOMPUTED_REDUCTION
    , __global OUTPUT2_TYPE* output_precomputed_reduction
#endif
    )
{
#if BLOCKS_PER_GROUP == 1
    const uint row_idx = (uint)get_global_id(2);
    const uint sglid = get_sub_group_local_id();
    const uint block_size = SIMD * VEC_SIZE;
#if CAN_USE_SG_BLOCK_IO && CAN_USE_FLAT_OFFSET
    const uint row_elem_offset = row_idx * (TOTAL_BLOCK_NUM * block_size);
    const uint row_scale_offset = row_idx * TOTAL_BLOCK_NUM;
#elif OUTPUT_DIMS == 4
    const uint f_num = INPUT0_FEATURE_NUM;
    const uint b_idx = (f_num > 0) ? (row_idx / f_num) : 0;
    const uint f_idx = (f_num > 0) ? (row_idx % f_num) : row_idx;
#endif

    for (uint global_block_idx = (uint)get_local_id(1); global_block_idx < TOTAL_BLOCK_NUM; global_block_idx += BLOCK_NUM) {
        const uint f_grp = global_block_idx * VEC_SIZE * SIMD / QUANTIZE_GROUP_SIZE;

#if CAN_USE_SG_BLOCK_IO && CAN_USE_FLAT_OFFSET
        const uint blk_in_offset = row_elem_offset + global_block_idx * block_size;
        const uint blk_out_offset = blk_in_offset;
#elif CAN_USE_SG_BLOCK_IO
#if OUTPUT_DIMS == 2
        const uint blk_in_offset = INPUT0_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE, 0, 0);
        const uint blk_out_offset = OUTPUT_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE, 0, 0);
#else
        const uint blk_in_offset = INPUT0_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE, 0);
        const uint blk_out_offset = OUTPUT_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE, 0);
#endif
#else
#if OUTPUT_DIMS == 2
        const uint input_offset = INPUT0_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0, 0);
        const uint output_offset = (OUTPUT_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0, 0)) / ELEMENTS_PER_BYTE;
#else
        const uint input_offset = (INPUT0_SIZE_X > 1)
            ? INPUT0_GET_INDEX(b_idx, f_idx, 0, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid)
            : INPUT0_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0);
        const uint output_offset = ((OUTPUT_SIZE_X > 1)
            ? OUTPUT_GET_INDEX(b_idx, f_idx, 0, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid)
            : OUTPUT_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0)) / ELEMENTS_PER_BYTE;
#endif
#endif

#if CAN_USE_SG_BLOCK_IO
        INPUT_VEC_TYPE val = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(DQ_SG_BLOCK_READ(input, blk_in_offset), VEC_SIZE);
#else
        INPUT_VEC_TYPE val = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(VLOAD_N(0, input + input_offset), VEC_SIZE);
#endif

        INPUT0_COMPUTE_TYPE grp_max = ACT_MIN_VAL;
        INPUT0_COMPUTE_TYPE max_value = 0.0h;
#if ASYMMETRIC_QUANTIZATION
        INPUT0_COMPUTE_TYPE grp_min = ACT_MIN_VAL;
        INPUT0_COMPUTE_TYPE min_value = 0.0h;
        unroll_for (int j = 0; j < VEC_SIZE; j++) {
            max_value = fmax(max_value, val[j]);
            min_value = fmin(min_value, val[j]);
        }
        grp_max = fmax(grp_max, max_value);
        grp_min = fmin(grp_min, min_value);
        max_value = sub_group_reduce_max(grp_max);
        min_value = sub_group_reduce_min(grp_min);
        OUTPUT1_TYPE scale = (OUTPUT1_TYPE)((CHAR_MAX - CHAR_MIN) / (max_value - min_value));
        OUTPUT2_TYPE zp = (OUTPUT2_TYPE)(-min_value * scale);
#else
        INPUT_VEC_TYPE abs_val = fabs(val);
        unroll_for (int j = 0; j < VEC_SIZE; j++) {
            max_value = fmax(max_value, abs_val[j]);
        }
        grp_max = fmax(grp_max, max_value);
        max_value = sub_group_reduce_max(grp_max);
        SCALE_TYPE scale = TO_SCALE_TYPE(OUTPUT_VAL_MAX) / max_value;
#endif

#if F4E2M1_OUTPUT
        MAKE_VECTOR_TYPE(SCALE_TYPE, VEC_SIZE) val_scaled = TO_TYPE_N(SCALE_TYPE, VEC_SIZE, val) * (MAKE_VECTOR_TYPE(SCALE_TYPE, VEC_SIZE))scale;
        val_scaled = clamp(val_scaled, -TO_SCALE_TYPE(OUTPUT_VAL_MAX), TO_SCALE_TYPE(OUTPUT_VAL_MAX));
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out_f4 = TO_TYPE_N_SAT(OUTPUT_TYPE, VEC_SIZE, val_scaled);
        VSTORE_F4(out_f4.data, 0, (uchar*)(&output[output_offset]));
#elif IS_F8
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out = DQ_COMPUTE_OUTPUT_VALUE_N(VEC_SIZE, val, scale);
        VSTORE_N(out, 0, &output[output_offset]);
#elif ASYMMETRIC_QUANTIZATION
        val *= scale;
        val += zp;
#if CAN_USE_SG_BLOCK_IO
        DQ_SG_BLOCK_WRITE(output, blk_out_offset, CAT(CONVERT_UCHAR_N, _rte)(val));
#else
        VSTORE_N(CAT(CONVERT_UCHAR_N, _rte)(val), 0, output + output_offset);
#endif
#else // i8 symmetric
        val *= scale;
#if CAN_USE_SG_BLOCK_IO
        DQ_SG_BLOCK_WRITE(output, blk_out_offset, CAT(CONVERT_CHAR_N, _rte)(val));
#else
        VSTORE_N(CAT(CONVERT_CHAR_N, _rte)(val), 0, output + output_offset);
#endif
#endif

#if GENERATE_PRECOMPUTED_REDUCTION
        int precomputed_reduction = 0;
        MAKE_VECTOR_TYPE(OUTPUT2_TYPE, VEC_SIZE) val_int = CAT(CONVERT_INT_N, _rte)(val);
        unroll_for (int j = 0; j < VEC_SIZE; j++) {
            precomputed_reduction += val_int[j];
        }
        precomputed_reduction = sub_group_reduce_add(precomputed_reduction);
#endif

        if (sglid == 0) {
#if CAN_USE_SG_BLOCK_IO && CAN_USE_FLAT_OFFSET
            const uint output_idx = row_scale_offset + f_grp;
#elif OUTPUT_DIMS == 2
            const int output_idx = OUTPUT1_GET_INDEX(row_idx, f_grp, 0, 0);
#else
            const int output_idx = (OUTPUT1_SIZE_X > 1)
                ? OUTPUT1_GET_INDEX(b_idx, f_idx, 0, f_grp)
                : OUTPUT1_GET_INDEX(b_idx, f_idx, f_grp, 0);
#endif
            output_scale[output_idx] = 1.0h / scale;
#if ASYMMETRIC_QUANTIZATION
            output_zp[output_idx] = convert_uchar_rte(zp);
#endif
#if !(IS_MXFP)
            FOR_PRECOMPUTED_REDUCTION(output_precomputed_reduction[output_idx] = precomputed_reduction);
#endif
        }
    }
#else
    const uint row_idx = (uint)get_global_id(2);
    const uint global_block_idx = (uint)get_global_id(1);
    const uint f_grp = global_block_idx * VEC_SIZE * SIMD / QUANTIZE_GROUP_SIZE;
    const uint sglid = get_sub_group_local_id();
    const uint blockid = (uint)get_global_id(1) % BLOCKS_PER_GROUP;
    const bool is_valid_block = (global_block_idx < TOTAL_BLOCK_NUM);
    const uint block_size = SIMD * VEC_SIZE;

#if CAN_USE_SG_BLOCK_IO && CAN_USE_FLAT_OFFSET
    const uint blk_in_offset = row_idx * (TOTAL_BLOCK_NUM * block_size) + global_block_idx * block_size;
    const uint blk_out_offset = blk_in_offset;
#else
#if OUTPUT_DIMS == 4
    const uint f_num = INPUT0_FEATURE_NUM;
    const uint b_idx = (f_num > 0) ? (row_idx / f_num) : 0;
    const uint f_idx = (f_num > 0) ? (row_idx % f_num) : row_idx;
#endif

#if CAN_USE_SG_BLOCK_IO
#if OUTPUT_DIMS == 2
    const uint blk_in_offset = INPUT0_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE, 0, 0) + blockid * block_size;
    const uint blk_out_offset = OUTPUT_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE, 0, 0) + blockid * block_size;
#else
    const uint blk_in_offset = INPUT0_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE, 0) + blockid * block_size;
    const uint blk_out_offset = OUTPUT_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE, 0) + blockid * block_size;
#endif
#else
#if OUTPUT_DIMS == 2
    const uint input_offset = INPUT0_GET_INDEX (row_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0, 0);
    const uint output_offset = (OUTPUT_GET_INDEX(row_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0, 0)) / ELEMENTS_PER_BYTE;
#else
    const uint input_offset = (INPUT0_SIZE_X > 1)
        ? INPUT0_GET_INDEX(b_idx, f_idx, 0, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid)
        : INPUT0_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0);
    const uint output_offset = ((OUTPUT_SIZE_X > 1)
        ? OUTPUT_GET_INDEX(b_idx, f_idx, 0, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid)
        : OUTPUT_GET_INDEX(b_idx, f_idx, f_grp * QUANTIZE_GROUP_SIZE + VEC_SIZE * sglid, 0)) / ELEMENTS_PER_BYTE;
#endif
#endif
#endif

#if BLOCKS_PER_GROUP > 1
    const uint local_id = get_local_id(1);
    __local INPUT0_COMPUTE_TYPE local_mem_max[BLOCK_NUM];
    __local INPUT0_COMPUTE_TYPE local_mem_min[BLOCK_NUM];
    FOR_PRECOMPUTED_REDUCTION(__local int local_mem_reduction[BLOCK_NUM]);
#endif

    INPUT_VEC_TYPE val;
    INPUT_VEC_TYPE abs_val;
    INPUT0_COMPUTE_TYPE grp_max = ACT_MIN_VAL;
    INPUT0_COMPUTE_TYPE grp_min = ACT_MIN_VAL;
    INPUT0_COMPUTE_TYPE max_value = 0.0h;
    INPUT0_COMPUTE_TYPE min_value = 0.0h;
    
    if (is_valid_block) {
#if CAN_USE_SG_BLOCK_IO
        val = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(DQ_SG_BLOCK_READ(input, blk_in_offset), VEC_SIZE);
#else
        val = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(VLOAD_N(0, input + input_offset + (blockid * block_size)), VEC_SIZE);
#endif
    } else {
        // Initialize with zero for skipped blocks  
        val = (INPUT_VEC_TYPE)(0);
    }

#if ASYMMETRIC_QUANTIZATION
    if (is_valid_block) {
        unroll_for (int j = 0; j < VEC_SIZE; j++) {
            max_value = fmax(max_value, val[j]);
            min_value = fmin(min_value, val[j]);
        }
        grp_max = fmax(grp_max, max_value);
        grp_min = fmin(grp_min, min_value);
    } else {
        grp_max = -INFINITY;
        grp_min = INFINITY;
    }
#else
    if (is_valid_block) {
        abs_val = fabs(val);

        unroll_for (int j = 0; j < VEC_SIZE; j++) {
            max_value = fmax(max_value, abs_val[j]);
        }

        grp_max = fmax(grp_max, max_value);
    } else {
        grp_max = -INFINITY;
    }
#endif

    max_value = sub_group_reduce_max(grp_max);
#if ASYMMETRIC_QUANTIZATION
    min_value = sub_group_reduce_min(grp_min);
#endif

#if BLOCKS_PER_GROUP > 1
    const uint blocks_per_group = QUANTIZE_GROUP_SIZE / block_size;
    const uint group_id = local_id / blocks_per_group;
    const uint block_in_group = local_id % blocks_per_group;
    const uint group_base_idx = group_id * blocks_per_group;

    if (sglid == 0) {
        local_mem_max[local_id] = max_value;
#if ASYMMETRIC_QUANTIZATION
        local_mem_min[local_id] = min_value;
#endif
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Aggregate max/min across all blocks in this quantization group
    max_value = fmax(max_value, local_mem_max[group_base_idx]);
#if ASYMMETRIC_QUANTIZATION
    min_value = fmin(min_value, local_mem_min[group_base_idx]);
#endif
    unroll_for (int j = 1; j < BLOCKS_PER_GROUP; j++) {
        max_value = fmax(max_value, local_mem_max[group_base_idx + j]);
#if ASYMMETRIC_QUANTIZATION
        min_value = fmin(min_value, local_mem_min[group_base_idx + j]);
#endif
    }
#endif

#if ASYMMETRIC_QUANTIZATION
    OUTPUT1_TYPE scale = (OUTPUT1_TYPE)((CHAR_MAX - CHAR_MIN) / (max_value - min_value));
    OUTPUT2_TYPE zp = (OUTPUT2_TYPE)(-min_value * scale);
#else
    SCALE_TYPE scale = TO_SCALE_TYPE(OUTPUT_VAL_MAX) / max_value;
#endif

    if (is_valid_block) {
#if F4E2M1_OUTPUT
        MAKE_VECTOR_TYPE(SCALE_TYPE, VEC_SIZE) val_scaled = TO_TYPE_N(SCALE_TYPE, VEC_SIZE, val) * (MAKE_VECTOR_TYPE(SCALE_TYPE, VEC_SIZE))scale;
        val_scaled = clamp(val_scaled, -TO_SCALE_TYPE(OUTPUT_VAL_MAX), TO_SCALE_TYPE(OUTPUT_VAL_MAX));
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out_f4 = TO_TYPE_N_SAT(OUTPUT_TYPE, VEC_SIZE, val_scaled);
        VSTORE_F4(out_f4.data, 0, (uchar*)(&output[output_offset + (blockid  * block_size) / ELEMENTS_PER_BYTE]));
#elif IS_F8
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out = DQ_COMPUTE_OUTPUT_VALUE_N(VEC_SIZE, val, scale);
        VSTORE_N(out, 0, &output[output_offset + (blockid * block_size)]);
#elif ASYMMETRIC_QUANTIZATION
        val *= scale;
        val += zp;
#if CAN_USE_SG_BLOCK_IO
        DQ_SG_BLOCK_WRITE(output, blk_out_offset, CAT(CONVERT_UCHAR_N, _rte)(val));
#else
        VSTORE_N(CAT(CONVERT_UCHAR_N, _rte)(val), 0, output + output_offset + (blockid * block_size));
#endif
#else // i8 symmetric
        val *= scale;
#if CAN_USE_SG_BLOCK_IO
        DQ_SG_BLOCK_WRITE(output, blk_out_offset, CAT(CONVERT_CHAR_N, _rte)(val));
#else
        VSTORE_N(CAT(CONVERT_CHAR_N, _rte)(val), 0, output + output_offset + (blockid * block_size));
#endif
#endif
    }

#if GENERATE_PRECOMPUTED_REDUCTION
    // Calculate local reduction for this work-item
    int precomputed_reduction = 0;
    MAKE_VECTOR_TYPE(OUTPUT2_TYPE, VEC_SIZE) val_int = CAT(CONVERT_INT_N, _rte)(val);
    unroll_for (int j = 0; j < VEC_SIZE; j++) {
        precomputed_reduction += val_int[j];
    }
    // Reduce within subgroup
    precomputed_reduction = sub_group_reduce_add(precomputed_reduction);

#if BLOCKS_PER_GROUP > 1
    // Store to local memory for cross-block aggregation
    if (sglid == 0) {
        local_mem_reduction[local_id] = precomputed_reduction;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    // Aggregate reduction across all blocks in this quantization group
    if (sglid == 0 && block_in_group == 0) {
        int total_reduction = 0;
        unroll_for (int j = 0; j < BLOCKS_PER_GROUP; j++) {
            total_reduction += local_mem_reduction[group_base_idx + j];
        }
        precomputed_reduction = total_reduction;
    }
#endif
#endif

    if (sglid == 0 && blockid == 0 && is_valid_block) {
#if CAN_USE_SG_BLOCK_IO && CAN_USE_FLAT_OFFSET
        const uint output_idx = row_idx * (TOTAL_BLOCK_NUM / BLOCKS_PER_GROUP) + f_grp;
#elif OUTPUT_DIMS == 2
        const int output_idx = OUTPUT1_GET_INDEX(row_idx, f_grp, 0, 0);
#else
        const int output_idx = (OUTPUT1_SIZE_X > 1)
            ? OUTPUT1_GET_INDEX(b_idx, f_idx, 0, f_grp)
            : OUTPUT1_GET_INDEX(b_idx, f_idx, f_grp, 0);
#endif

        output_scale[output_idx] = 1.0h / scale;
#if ASYMMETRIC_QUANTIZATION
        output_zp[output_idx] = convert_uchar_rte(zp);
#endif
#if !(IS_MXFP)
        FOR_PRECOMPUTED_REDUCTION(output_precomputed_reduction[output_idx] = precomputed_reduction);
#endif
    }
#endif
}

// ***********************************************
#elif DYNAMIC_QUANTIZAION_IMPL_MODE == MODE_PER_TOKEN
// ***********************************************

#if GENERATE_PRECOMPUTED_REDUCTION != 0
#error "UNIMPLMENTED: precomputed_reduction generation"
#endif

REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(dynamic_quantize_gpu_opt)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    __global OUTPUT1_TYPE* output_scale
#if ASYMMETRIC_QUANTIZATION
    , __global OUTPUT2_TYPE* output_zp
#endif
    )
{
    const uint bf = (uint)get_global_id(2);
    const uint sglid = get_sub_group_local_id();
    const uint local_id = (uint)get_local_id(1);

    const uint block_size = SIMD * VEC_SIZE;
#if OUTPUT_DIMS == 2
    const uint in_b_offset = INPUT0_GET_INDEX(bf, 0, 0, 0);
    const uint out_b_offset = OUTPUT_GET_INDEX(bf, 0, 0, 0);
#else
    const uint f_num = INPUT0_FEATURE_NUM;
    const uint b_idx = (f_num > 0) ? (bf / f_num) : 0;
    const uint f_idx = (f_num > 0) ? (bf % f_num) : bf;
    const uint in_b_offset = INPUT0_GET_INDEX(b_idx, f_idx, 0, 0);
    const uint out_b_offset = OUTPUT_GET_INDEX(b_idx, f_idx, 0, 0);
#endif
#if !CAN_USE_SG_BLOCK_IO
    const uint in_offset = in_b_offset + VEC_SIZE * sglid;
    const uint out_offset = out_b_offset + VEC_SIZE * sglid;
    const uint output_byte_offset = out_offset / ELEMENTS_PER_BYTE;
#endif

    const uint iteration = ALIGNED_BLOCK_NUM / BLOCK_NUM;

#if BLOCK_NUM > 1
    __local INPUT0_COMPUTE_TYPE local_mem_max[BLOCK_NUM];
#if ASYMMETRIC_QUANTIZATION
    __local INPUT0_COMPUTE_TYPE local_mem_min[BLOCK_NUM];
#endif
#endif

    INPUT_VEC_TYPE val[iteration];
    INPUT_VEC_TYPE abs_val;
    INPUT0_COMPUTE_TYPE grp_max = ACT_MIN_VAL;
    INPUT0_COMPUTE_TYPE grp_min = ACT_MIN_VAL;
    INPUT0_COMPUTE_TYPE max_value = 0.0h;
    INPUT0_COMPUTE_TYPE min_value = 0.0h;

    unroll_for(int i = 0; i < iteration; ++i) {
        const uint blk_idx = (uint)i * BLOCK_NUM + local_id;
        if (blk_idx >= TOTAL_BLOCK_NUM)
            continue;

#if CAN_USE_SG_BLOCK_IO
        val[i] = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(DQ_SG_BLOCK_READ(input, in_b_offset + blk_idx * block_size), VEC_SIZE);
#else
        val[i] = DECODE_INPUT0_COMPUTE_VECTOR_TYPE(VLOAD_N(0, input + in_offset + blk_idx * block_size), VEC_SIZE);
#endif
#if ASYMMETRIC_QUANTIZATION
        unroll_for (int j = 0; j < VEC_SIZE; j++) {
            max_value = fmax(max_value, val[i][j]);
            min_value = fmin(min_value, val[i][j]);
        }
        grp_max = fmax(grp_max, max_value);
        grp_min = fmin(grp_min, min_value);
#else
        abs_val = fabs(val[i]);

        unroll_for (int j = 0; j < VEC_SIZE; j++)
            max_value = fmax(max_value, abs_val[j]);

        grp_max = fmax(grp_max, max_value);
#endif
    }

    max_value = sub_group_reduce_max(grp_max);
#if ASYMMETRIC_QUANTIZATION
    min_value = sub_group_reduce_min(grp_min);
#endif

#if BLOCK_NUM > 1
    if (sglid == 0) {
        local_mem_max[local_id] = max_value;
#if ASYMMETRIC_QUANTIZATION
        local_mem_min[local_id] = min_value;
#endif
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    INPUT0_COMPUTE_TYPE slm_max = (sglid < BLOCK_NUM) ? local_mem_max[sglid] : local_mem_max[0];
#if BLOCK_NUM > SIMD
    if (sglid + SIMD < BLOCK_NUM) {
        slm_max = fmax(slm_max, local_mem_max[sglid + SIMD]);
    }
#endif
    max_value = sub_group_reduce_max(slm_max);

#if ASYMMETRIC_QUANTIZATION
    INPUT0_COMPUTE_TYPE slm_min = (sglid < BLOCK_NUM) ? local_mem_min[sglid] : local_mem_min[0];
#if BLOCK_NUM > SIMD
    if (sglid + SIMD < BLOCK_NUM) {
        slm_min = fmin(slm_min, local_mem_min[sglid + SIMD]);
    }
#endif
    min_value = sub_group_reduce_min(slm_min);
#endif
#endif

#if ASYMMETRIC_QUANTIZATION
    OUTPUT1_TYPE scale = (OUTPUT1_TYPE)((CHAR_MAX - CHAR_MIN) / (max_value - min_value));
    OUTPUT2_TYPE zp = (OUTPUT2_TYPE)(-min_value * scale);
#else
    SCALE_TYPE scale = TO_SCALE_TYPE(OUTPUT_VAL_MAX) / max_value;
#endif


    unroll_for(int i = 0; i < iteration; ++i) {
        const uint blk_idx = (uint)i * BLOCK_NUM + local_id;
        if (blk_idx >= TOTAL_BLOCK_NUM)
            continue;

        MAKE_VECTOR_TYPE(SCALE_TYPE, VEC_SIZE) val_scaled = TO_TYPE_N(SCALE_TYPE, VEC_SIZE, val[i]) * (MAKE_VECTOR_TYPE(SCALE_TYPE, VEC_SIZE))scale;
#if F4E2M1_OUTPUT
        val_scaled = clamp(val_scaled, -TO_SCALE_TYPE(OUTPUT_VAL_MAX), TO_SCALE_TYPE(OUTPUT_VAL_MAX));
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out_f4 = TO_TYPE_N_SAT(OUTPUT_TYPE, VEC_SIZE, val_scaled);
        VSTORE_F4(out_f4.data, 0, (uchar*)(&output[output_byte_offset + (blk_idx * block_size) / ELEMENTS_PER_BYTE]));
#elif IS_F8
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, VEC_SIZE) out = DQ_COMPUTE_OUTPUT_VALUE_N(VEC_SIZE, val[i], scale);
        VSTORE_N(out, 0, &output[out_offset + blk_idx * block_size]);
#elif ASYMMETRIC_QUANTIZATION
        val[i] = TO_TYPE_N(INPUT0_COMPUTE_TYPE, VEC_SIZE, val_scaled);
        val[i] += zp;
#if CAN_USE_SG_BLOCK_IO
        DQ_SG_BLOCK_WRITE(output, out_b_offset + blk_idx * block_size, CAT(CONVERT_UCHAR_N, _rte)(val[i]));
#else
        VSTORE_N(CAT(CONVERT_UCHAR_N, _rte)(val[i]), 0, output + out_offset + blk_idx * block_size);
#endif
#else // i8 symmetric
        val[i] = TO_TYPE_N(INPUT0_COMPUTE_TYPE, VEC_SIZE, val_scaled);
#if CAN_USE_SG_BLOCK_IO
        DQ_SG_BLOCK_WRITE(output, out_b_offset + blk_idx * block_size, CAT(CONVERT_CHAR_N, _rte)(val[i]));
#else
        VSTORE_N(CAT(CONVERT_CHAR_N, _rte)(val[i]), 0, output + out_offset + blk_idx * block_size);
#endif
#endif
    }

    if (sglid == 0 && local_id == 0) {
        output_scale[bf] = 1.0h / scale;
#if ASYMMETRIC_QUANTIZATION
        output_zp[bf] = convert_uchar_rte(zp);
#endif
    }
}

#else   // DYNAMIC_QUANTIZAION_IMPL_MODE
#error Unimplemented IMPL_MODE
#endif  // DYNAMIC_QUANTIZAION_IMPL_MODE

#ifdef DQ_SG_BLOCK_READ
#undef DQ_SG_BLOCK_READ
#undef DQ_SG_BLOCK_WRITE
#endif
