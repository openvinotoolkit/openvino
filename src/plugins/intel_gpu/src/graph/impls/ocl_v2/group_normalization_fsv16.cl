// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"

#if HAS_FUSED_OPS
#define NORM_TO_OUT(val_f32, yx_val, dst_elem)                           \
    do {                                                                 \
        if (f_valid) {                                                   \
            float normalized = fma((val_f32) - mean, eff_scale, bias_f); \
            const uint y = (yx_val) / OUTPUT_SIZE_X;                     \
            const uint x = (yx_val) % OUTPUT_SIZE_X;                     \
            FUSED_OPS;                                                   \
            (dst_elem) = TO_OUTPUT_TYPE_SAT(FUSED_OPS_RESULT);           \
        } else {                                                         \
            (dst_elem) = OUTPUT_VAL_ZERO;                                \
        }                                                                \
    } while (0)
#else
#define NORM_TO_OUT(val_f32, yx_val, dst_elem)                           \
    do {                                                                 \
        if (f_valid) {                                                   \
            float normalized = fma((val_f32) - mean, eff_scale, bias_f); \
            (dst_elem) = TO_OUTPUT_TYPE_SAT(normalized);                 \
        } else {                                                         \
            (dst_elem) = OUTPUT_VAL_ZERO;                                \
        }                                                                \
    } while (0)
#endif

#ifdef GROUP_NORM_KERNEL_FUSED
REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(group_norm_fused)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* scale,
    const __global INPUT2_TYPE* bias,
#if HAS_FUSED_OPS_DECLS
    FUSED_OPS_DECLS,
#endif
    __global OUTPUT_TYPE* restrict output
) {
    const uint data_set_size = INPUT0_SIZE_X * INPUT0_SIZE_Y;
    if (data_set_size == 0 || INPUT0_FEATURE_NUM == 0 || INPUT0_BATCH_NUM == 0) {
        return;
    }

    const uint data_set_idx = get_global_id(1);
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();
    const uint num_sg = get_num_sub_groups();

    const uint aligned_f = ALIGN(INPUT0_FEATURE_NUM, FSV);
    const uint f_blocks = aligned_f / FSV;
    const uint b = data_set_idx / f_blocks;
    if (b >= INPUT0_BATCH_NUM) {
        return;
    }
    const uint f_base = (data_set_idx % f_blocks) * FSV;
    const uint f = f_base + sglid;
    const uint in_base = INPUT0_GET_INDEX(b, f_base, 0, 0);

    const uint num_vec8 = data_set_size / 8;
    const uint vec8_pixels = num_vec8 * 8;

    float4 sum4 = (float4)(0.0f);
    float4 sqr4 = (float4)(0.0f);

    for (uint blk = sgid; blk < num_vec8; blk += num_sg) {
        const MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) v = DT_INPUT_BLOCK_READ8(input, in_base + blk * 8 * FSV);
        const float4 lo = (float4)(convert_float(v.s0), convert_float(v.s1), convert_float(v.s2), convert_float(v.s3));
        const float4 hi = (float4)(convert_float(v.s4), convert_float(v.s5), convert_float(v.s6), convert_float(v.s7));
        sum4 += lo + hi;
        sqr4 = fma(lo, lo, sqr4);
        sqr4 = fma(hi, hi, sqr4);
    }

    float sum = (sum4.s0 + sum4.s1) + (sum4.s2 + sum4.s3);
    float sqr_sum = (sqr4.s0 + sqr4.s1) + (sqr4.s2 + sqr4.s3);

    if (sgid == 0) {
        for (uint p = vec8_pixels; p < data_set_size; ++p) {
            const float d = convert_float(input[in_base + p * FSV + sglid]);
            sum += d;
            sqr_sum = fma(d, d, sqr_sum);
        }
    }

    __local float slm_sum[MAX_SUB_GROUPS][FSV];
    __local float slm_sqr[MAX_SUB_GROUPS][FSV];

    slm_sum[sgid][sglid] = sum;
    slm_sqr[sgid][sglid] = sqr_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    const uint group_size = INPUT0_FEATURE_NUM / NUM_GROUPS;
#if defined(cl_intel_subgroups)
    if (sgid == 0) {
        float total_sum = slm_sum[0][sglid];
        float total_sqr = slm_sqr[0][sglid];
        for (uint s = 1; s < num_sg; ++s) {
            total_sum += slm_sum[s][sglid];
            total_sqr += slm_sqr[s][sglid];
        }

        if (group_size >= 2) {
            total_sum += intel_sub_group_shuffle_xor(total_sum, 1);
            total_sqr += intel_sub_group_shuffle_xor(total_sqr, 1);
        }
        if (group_size >= 4) {
            total_sum += intel_sub_group_shuffle_xor(total_sum, 2);
            total_sqr += intel_sub_group_shuffle_xor(total_sqr, 2);
        }
        if (group_size >= 8) {
            total_sum += intel_sub_group_shuffle_xor(total_sum, 4);
            total_sqr += intel_sub_group_shuffle_xor(total_sqr, 4);
        }
        if (group_size >= 16) {
            total_sum += intel_sub_group_shuffle_xor(total_sum, 8);
            total_sqr += intel_sub_group_shuffle_xor(total_sqr, 8);
        }

        const float inv_n = 1.0f / (convert_float(data_set_size) * convert_float(group_size));
        const float mean_val = total_sum * inv_n;
        const float var_val = fmax(total_sqr * inv_n - mean_val * mean_val, 0.0f);
        slm_sum[0][sglid] = mean_val;
        slm_sqr[0][sglid] = rsqrt(var_val + EPSILON);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mean = slm_sum[0][sglid];
    const float inv_std = slm_sqr[0][sglid];
#else
    if (sgid == 0) {
        float total_sum = slm_sum[0][sglid];
        float total_sqr = slm_sqr[0][sglid];
        for (uint s = 1; s < num_sg; ++s) {
            total_sum += slm_sum[s][sglid];
            total_sqr += slm_sqr[s][sglid];
        }
        slm_sum[0][sglid] = total_sum;
        slm_sqr[0][sglid] = total_sqr;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sgid == 0) {
        const uint g_start = (sglid / group_size) * group_size;
        float g_sum = 0.0f;
        float g_sqr = 0.0f;
        for (uint c = 0; c < group_size; ++c) {
            g_sum += slm_sum[0][g_start + c];
            g_sqr += slm_sqr[0][g_start + c];
        }
        const float inv_n = 1.0f / (convert_float(data_set_size) * convert_float(group_size));
        const float mean_val = g_sum * inv_n;
        const float var_val = fmax(g_sqr * inv_n - mean_val * mean_val, 0.0f);
        slm_sum[1][sglid] = mean_val;
        slm_sqr[1][sglid] = rsqrt(var_val + EPSILON);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float mean = slm_sum[1][sglid];
    const float inv_std = slm_sqr[1][sglid];
#endif

    const uint out_base = OUTPUT_GET_INDEX(b, f_base, 0, 0);
    const bool f_valid = (f < OUTPUT_FEATURE_NUM);
    const float scale_f = f_valid ? convert_float(scale[f]) : 0.0f;
    const float bias_f = f_valid ? convert_float(bias[f]) : 0.0f;
    const float eff_scale = inv_std * scale_f;

    for (uint blk = sgid; blk < num_vec8; blk += num_sg) {
        const uint yx_base = blk * 8;
        const MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) v = DT_INPUT_BLOCK_READ8(input, in_base + yx_base * FSV);
        MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out_v;
        NORM_TO_OUT(convert_float(v.s0), yx_base + 0, out_v.s0);
        NORM_TO_OUT(convert_float(v.s1), yx_base + 1, out_v.s1);
        NORM_TO_OUT(convert_float(v.s2), yx_base + 2, out_v.s2);
        NORM_TO_OUT(convert_float(v.s3), yx_base + 3, out_v.s3);
        NORM_TO_OUT(convert_float(v.s4), yx_base + 4, out_v.s4);
        NORM_TO_OUT(convert_float(v.s5), yx_base + 5, out_v.s5);
        NORM_TO_OUT(convert_float(v.s6), yx_base + 6, out_v.s6);
        NORM_TO_OUT(convert_float(v.s7), yx_base + 7, out_v.s7);
        DT_OUTPUT_BLOCK_WRITE8(output, out_base + yx_base * FSV, out_v);
    }

    if (sgid == 0) {
        for (uint p = vec8_pixels; p < data_set_size; ++p) {
            const float d = convert_float(input[in_base + p * FSV + sglid]);
            OUTPUT_TYPE out_val;
            NORM_TO_OUT(d, p, out_val);
            output[out_base + p * FSV + sglid] = out_val;
        }
    }
}
#elif GROUP_NORM_KERNEL_FEATURE_MEAN_SQR_MEAN
REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(calc_mean_sqr_mean_per_feature)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global float* internal_mean,
    __global float* internal_variance
) {
    const uint data_set_size = INPUT0_SIZE_X * INPUT0_SIZE_Y;
    if (data_set_size == 0 || INPUT0_FEATURE_NUM == 0 || INPUT0_BATCH_NUM == 0) {
        return;
    }

    const uint data_set_idx = get_global_id(1);
    const uint split_id = get_global_id(2);
    const uint num_splits = get_global_size(2);
    const uint sgid = get_sub_group_id();
    const uint sglid = get_sub_group_local_id();
    const uint num_sg = get_num_sub_groups();

    const uint aligned_f = ALIGN(INPUT0_FEATURE_NUM, FSV);
    const uint f_blocks = aligned_f / FSV;
    const uint b = data_set_idx / f_blocks;
    if (b >= INPUT0_BATCH_NUM) {
        return;
    }
    const uint f_base = (data_set_idx % f_blocks) * FSV;

    const uint tile_size = CEIL_DIV(data_set_size, num_splits);
    const uint aligned_tile = (tile_size >= 8) ? ALIGN(tile_size, 8) : tile_size;
    const uint p_start = MIN(split_id * aligned_tile, data_set_size);
    const uint p_end = MIN(p_start + aligned_tile, data_set_size);
    const uint tile_pixels = p_end - p_start;

    const uint in_base = INPUT0_GET_INDEX(b, f_base, 0, 0);
    const bool input_spatial_contiguous =
        (INPUT0_PAD_BEFORE_SIZE_X == 0 && INPUT0_PAD_AFTER_SIZE_X == 0);

    float sum = 0.0f;
    float sqr_sum = 0.0f;

    if (input_spatial_contiguous) {
        const uint num_vec8 = tile_pixels / 8;
        const uint vec8_end = p_start + num_vec8 * 8;

        float4 sum4 = (float4)(0.0f);
        float4 sqr4 = (float4)(0.0f);

        for (uint blk = sgid; blk < num_vec8; blk += num_sg) {
            const uint p = p_start + blk * 8;
            const MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) v = DT_INPUT_BLOCK_READ8(input, in_base + p * FSV);
            const float4 lo = (float4)(convert_float(v.s0), convert_float(v.s1), convert_float(v.s2), convert_float(v.s3));
            const float4 hi = (float4)(convert_float(v.s4), convert_float(v.s5), convert_float(v.s6), convert_float(v.s7));
            sum4 += lo + hi;
            sqr4 = fma(lo, lo, sqr4);
            sqr4 = fma(hi, hi, sqr4);
        }

        sum = (sum4.s0 + sum4.s1) + (sum4.s2 + sum4.s3);
        sqr_sum = (sqr4.s0 + sqr4.s1) + (sqr4.s2 + sqr4.s3);

        if (sgid == 0) {
            for (uint p = vec8_end; p < p_end; ++p) {
                const float d = convert_float(input[in_base + p * FSV + sglid]);
                sum += d;
                sqr_sum = fma(d, d, sqr_sum);
            }
        }
    } else {
        const uint y_pitch = (INPUT0_SIZE_X + INPUT0_PAD_BEFORE_SIZE_X + INPUT0_PAD_AFTER_SIZE_X) * FSV;
        for (uint p = p_start + sgid; p < p_end; p += num_sg) {
            const uint y = p / INPUT0_SIZE_X;
            const uint x = p % INPUT0_SIZE_X;
            const float d = convert_float(input[in_base + y * y_pitch + x * FSV + sglid]);
            sum += d;
            sqr_sum = fma(d, d, sqr_sum);
        }
    }

    __local float slm_sum[MAX_SUB_GROUPS][FSV];
    __local float slm_sqr[MAX_SUB_GROUPS][FSV];

    slm_sum[sgid][sglid] = sum;
    slm_sqr[sgid][sglid] = sqr_sum;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sgid == 0 && (f_base + sglid) < INPUT0_FEATURE_NUM) {
        float total_sum = slm_sum[0][sglid];
        float total_sqr = slm_sqr[0][sglid];
        for (uint s = 1; s < num_sg; ++s) {
            total_sum += slm_sum[s][sglid];
            total_sqr += slm_sqr[s][sglid];
        }
        const uint out_idx = (split_id * INPUT0_BATCH_NUM + b) * INPUT0_FEATURE_NUM + f_base + sglid;
        internal_mean[out_idx] = total_sum;
        internal_variance[out_idx] = total_sqr;
    }
}
#elif GROUP_NORM_KERNEL_GROUP_MEAN_VARIANCE
REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(calc_mean_variance_per_group)(
    OPTIONAL_SHAPE_INFO_ARG
    __global float* internal_mean,
    __global float* internal_variance,
    const uint num_splits
) {
    const uint g = get_group_id(0);
    const uint b = get_group_id(1);
    const uint lid = get_local_id(0);
    const uint lws = get_local_size(0);

    const uint data_set_size = INPUT0_SIZE_X * INPUT0_SIZE_Y;
    if (b >= INPUT0_BATCH_NUM || data_set_size == 0 || INPUT0_FEATURE_NUM == 0) {
        return;
    }

    const uint f_num = INPUT0_FEATURE_NUM;
    const uint group_size = f_num / NUM_GROUPS;
    const uint f_start = g * group_size;
    const uint total_items = num_splits * group_size;

    float sum = 0.0f;
    float sqr_sum = 0.0f;
    for (uint idx = lid; idx < total_items; idx += lws) {
        const uint s = idx / group_size;
        const uint c = idx % group_size;
        const uint buf_idx = (s * INPUT0_BATCH_NUM + b) * f_num + f_start + c;
        sum += internal_mean[buf_idx];
        sqr_sum += internal_variance[buf_idx];
    }

    const float total_sum = work_group_reduce_add(sum);
    const float total_sqr = work_group_reduce_add(sqr_sum);

    barrier(CLK_GLOBAL_MEM_FENCE);

    const float inv_n = 1.0f / (convert_float(data_set_size) * convert_float(group_size));
    const float mean = total_sum * inv_n;
    const float var = fmax(total_sqr * inv_n - mean * mean, 0.0f);
    const float inv_std = rsqrt(var + EPSILON);

    const uint base_out = b * f_num + f_start;
    for (uint c = lid; c < group_size; c += lws) {
        internal_mean[base_out + c] = mean;
        internal_variance[base_out + c] = inv_std;
    }
}
#elif GROUP_NORM_KERNEL_FINAL
REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(group_normalization_b_fs_yx_fsv16)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    const __global INPUT1_TYPE* scale,
    const __global INPUT2_TYPE* bias,
    __global OUTPUT_TYPE* restrict output,
#if HAS_FUSED_OPS_DECLS
    FUSED_OPS_DECLS,
#endif
    const __global float* internal_mean,
    const __global float* internal_variance
) {
    const uint data_set_size = OUTPUT_SIZE_X * OUTPUT_SIZE_Y;
    if (data_set_size == 0 || OUTPUT_FEATURE_NUM == 0 || OUTPUT_BATCH_NUM == 0) {
        return;
    }

    const uint data_set_idx = get_global_id(1);
    const uint sglid = get_sub_group_local_id();
    const uint global_sg_id = get_group_id(0) * get_num_sub_groups() + get_sub_group_id();

    const uint aligned_f = ALIGN(OUTPUT_FEATURE_NUM, FSV);
    const uint f_blocks = aligned_f / FSV;
    const uint b = data_set_idx / f_blocks;
    const uint f_base = (data_set_idx % f_blocks) * FSV;
    const uint f = f_base + sglid;

    const uint p_start = global_sg_id * (FINAL_BLOCKS_PER_SG * 8);
    if (p_start >= data_set_size || b >= OUTPUT_BATCH_NUM) {
        return;
    }
    const uint p_end = MIN(p_start + FINAL_BLOCKS_PER_SG * 8, data_set_size);

    const bool f_valid = (f < OUTPUT_FEATURE_NUM);
    const uint bf = b * OUTPUT_FEATURE_NUM + f;
    const float mean = f_valid ? internal_mean[bf] : 0.0f;
    const float inv_std = f_valid ? internal_variance[bf] : 0.0f;
    const float scale_f = f_valid ? convert_float(scale[f]) : 0.0f;
    const float bias_f = f_valid ? convert_float(bias[f]) : 0.0f;
    const float eff_scale = inv_std * scale_f;

    const bool input_spatial_contiguous =
        (INPUT0_PAD_BEFORE_SIZE_X == 0 && INPUT0_PAD_AFTER_SIZE_X == 0);
#ifdef OUTPUT_LAYOUT_B_FS_YX_FSV16
    const bool output_block_contiguous =
        (OUTPUT_PAD_BEFORE_SIZE_X == 0 && OUTPUT_PAD_AFTER_SIZE_X == 0 &&
         (OUTPUT_PAD_BEFORE_FEATURE_NUM % FSV) == 0);
#else
    const bool output_block_contiguous = false;
#endif

    const uint in_base = INPUT0_GET_INDEX(b, f_base, 0, 0);

    if (input_spatial_contiguous && output_block_contiguous) {
        const uint out_base = OUTPUT_GET_INDEX(b, f_base, 0, 0);
        const uint tile_pixels = p_end - p_start;
        const uint num_vec8 = tile_pixels / 8;

        for (uint blk = 0; blk < num_vec8; ++blk) {
            const uint yx_base = p_start + blk * 8;
            const MAKE_VECTOR_TYPE(INPUT0_TYPE, 8) v = DT_INPUT_BLOCK_READ8(input, in_base + yx_base * FSV);
            MAKE_VECTOR_TYPE(OUTPUT_TYPE, 8) out_v;
            NORM_TO_OUT(convert_float(v.s0), yx_base + 0, out_v.s0);
            NORM_TO_OUT(convert_float(v.s1), yx_base + 1, out_v.s1);
            NORM_TO_OUT(convert_float(v.s2), yx_base + 2, out_v.s2);
            NORM_TO_OUT(convert_float(v.s3), yx_base + 3, out_v.s3);
            NORM_TO_OUT(convert_float(v.s4), yx_base + 4, out_v.s4);
            NORM_TO_OUT(convert_float(v.s5), yx_base + 5, out_v.s5);
            NORM_TO_OUT(convert_float(v.s6), yx_base + 6, out_v.s6);
            NORM_TO_OUT(convert_float(v.s7), yx_base + 7, out_v.s7);
            DT_OUTPUT_BLOCK_WRITE8(output, out_base + yx_base * FSV, out_v);
        }

        for (uint p = p_start + num_vec8 * 8; p < p_end; ++p) {
            const float d = convert_float(input[in_base + p * FSV + sglid]);
            OUTPUT_TYPE out_val;
            NORM_TO_OUT(d, p, out_val);
            output[out_base + p * FSV + sglid] = out_val;
        }
    } else {
        const uint in_y_pitch = (INPUT0_SIZE_X + INPUT0_PAD_BEFORE_SIZE_X + INPUT0_PAD_AFTER_SIZE_X) * FSV;
        for (uint p = p_start; p < p_end; ++p) {
            const uint y = p / OUTPUT_SIZE_X;
            const uint x = p % OUTPUT_SIZE_X;
            if (f_valid) {
                const float d = convert_float(input[in_base + y * in_y_pitch + x * FSV + sglid]);
                float normalized = fma(d - mean, eff_scale, bias_f);
                const uint out_idx = OUTPUT_GET_INDEX(b, f, y, x);
                #if HAS_FUSED_OPS
                    FUSED_OPS;
                    output[out_idx] = TO_OUTPUT_TYPE_SAT(FUSED_OPS_RESULT);
                #else
                    output[out_idx] = TO_OUTPUT_TYPE_SAT(normalized);
                #endif
            } else {
                #ifdef OUTPUT_LAYOUT_B_FS_YX_FSV16
                    if ((OUTPUT_PAD_BEFORE_FEATURE_NUM % FSV) == 0) {
                        output[OUTPUT_GET_INDEX(b, f, y, x)] = OUTPUT_VAL_ZERO;
                    }
                #endif
            }
        }
    }
}
#endif

#undef NORM_TO_OUT
