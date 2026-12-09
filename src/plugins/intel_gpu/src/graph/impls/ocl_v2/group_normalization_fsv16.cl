// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"
#include "include/batch_headers/sub_group_block_read.cl"
#include "include/batch_headers/sub_group_block_write.cl"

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
    const uint sglid = get_sub_group_local_id();
    const uint sg_id = get_sub_group_id();
    const uint num_sg = LWS0 / FSV;
    const uint data_set_idx = get_global_id(1);
    const uint num_f_blocks = (INPUT0_FEATURE_NUM + FSV - 1u) / FSV;
    const uint b = data_set_idx / num_f_blocks;
    const uint f_base = (data_set_idx % num_f_blocks) * FSV;
    const uint f = f_base + sglid;
    const uint S = INPUT0_SIZE_Y * INPUT0_SIZE_X;
    const uint in_base = INPUT0_GET_INDEX(b, f_base, 0, 0);

    float sum = 0.0f;
    float sqr_sum = 0.0f;

#if INPUT0_TYPE_SIZE == 2 && INPUT0_IS_FP
    const uint vec_end = S & ~7u;
    for (uint yx = sg_id * 8u; yx < vec_end; yx += num_sg * 8u) {
        const half8 hv = as_half8(_sub_group_block_read_us8((const __global ushort*)(input + in_base + yx * FSV)));
        const float4 f0 = convert_float4(hv.lo);
        const float4 f1 = convert_float4(hv.hi);
        sum += (f0.s0 + f0.s1) + (f0.s2 + f0.s3) + (f1.s0 + f1.s1) + (f1.s2 + f1.s3);
        sqr_sum = fma(f0.s0, f0.s0, sqr_sum);
        sqr_sum = fma(f0.s1, f0.s1, sqr_sum);
        sqr_sum = fma(f0.s2, f0.s2, sqr_sum);
        sqr_sum = fma(f0.s3, f0.s3, sqr_sum);
        sqr_sum = fma(f1.s0, f1.s0, sqr_sum);
        sqr_sum = fma(f1.s1, f1.s1, sqr_sum);
        sqr_sum = fma(f1.s2, f1.s2, sqr_sum);
        sqr_sum = fma(f1.s3, f1.s3, sqr_sum);
    }
    for (uint yx = vec_end + sg_id; yx < S; yx += num_sg) {
        const float v = convert_float(input[in_base + yx * FSV + sglid]);
        sum += v;
        sqr_sum = fma(v, v, sqr_sum);
    }
#elif INPUT0_TYPE_SIZE == 4 && INPUT0_IS_FP
    const uint vec_end = S & ~3u;
    for (uint yx = sg_id * 4u; yx < vec_end; yx += num_sg * 4u) {
        const float4 fv = as_float4(_sub_group_block_read4((const __global uint*)(input + in_base + yx * FSV)));
        sum += (fv.s0 + fv.s1) + (fv.s2 + fv.s3);
        sqr_sum = fma(fv.s0, fv.s0, sqr_sum);
        sqr_sum = fma(fv.s1, fv.s1, sqr_sum);
        sqr_sum = fma(fv.s2, fv.s2, sqr_sum);
        sqr_sum = fma(fv.s3, fv.s3, sqr_sum);
    }
    for (uint yx = vec_end + sg_id; yx < S; yx += num_sg) {
        const float v = input[in_base + yx * FSV + sglid];
        sum += v;
        sqr_sum = fma(v, v, sqr_sum);
    }
#else
    for (uint yx = sg_id; yx < S; yx += num_sg) {
        const float v = convert_float(input[in_base + yx * FSV + sglid]);
        sum += v;
        sqr_sum = fma(v, v, sqr_sum);
    }
#endif

    __local float slm_sum[SLM_SIZE];
    __local float slm_sqr[SLM_SIZE];
    if (num_sg > 1u) {
        slm_sum[sg_id * FSV + sglid] = sum;
        slm_sqr[sg_id * FSV + sglid] = sqr_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        sum = 0.0f;
        sqr_sum = 0.0f;
        for (uint k = 0u; k < num_sg; ++k) {
            sum += slm_sum[k * FSV + sglid];
            sqr_sum += slm_sqr[k * FSV + sglid];
        }
    }

    if (f >= INPUT0_FEATURE_NUM) {
        sum = 0.0f;
        sqr_sum = 0.0f;
    }

    const uint group_size = INPUT0_FEATURE_NUM / NUM_GROUPS;
#ifdef cl_intel_subgroups
    for (uint off = 1u; off < group_size; off <<= 1u) {
        sum += intel_sub_group_shuffle_xor(sum, off);
        sqr_sum += intel_sub_group_shuffle_xor(sqr_sum, off);
    }
#else
    for (uint off = 1u; off < group_size; off <<= 1u) {
        sum += sub_group_broadcast(sum, sglid ^ off);
        sqr_sum += sub_group_broadcast(sqr_sum, sglid ^ off);
    }
#endif

    const float inv_count = 1.0f / ((float)S * (float)group_size);
    const float mean_f = sum * inv_count;
    const float var_f = fma(-mean_f, mean_f, sqr_sum * inv_count);
    const float inv_std_f = native_rsqrt(fmax(var_f, 0.0f) + (float)EPSILON);

    const float alpha_f = (f < OUTPUT_FEATURE_NUM) ? (inv_std_f * convert_float(scale[f])) : 0.0f;
    const float bias_f = (f < OUTPUT_FEATURE_NUM) ? convert_float(bias[f]) : 0.0f;
    const uint out_base = OUTPUT_GET_INDEX(b, f_base, 0, 0);

#if INPUT0_TYPE_SIZE == 2 && OUTPUT_TYPE_SIZE == 2 && INPUT0_IS_FP && OUTPUT_IS_FP
    for (uint yx = sg_id * 8u; yx < vec_end; yx += num_sg * 8u) {
        const half8 hv = as_half8(_sub_group_block_read_us8((const __global ushort*)(input + in_base + yx * FSV)));
        const half hv_arr[8] = {hv.s0, hv.s1, hv.s2, hv.s3, hv.s4, hv.s5, hv.s6, hv.s7};
        ushort out_arr[8];
    #if HAS_FUSED_OPS
        uint y = yx / OUTPUT_SIZE_X;
        uint x = yx - y * OUTPUT_SIZE_X;
    #endif
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (f < OUTPUT_FEATURE_NUM) {
                ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(convert_float(hv_arr[k]) - mean_f, alpha_f, bias_f));
            #if HAS_FUSED_OPS
                FUSED_OPS;
                out_arr[k] = as_ushort(TO_OUTPUT_TYPE(FUSED_OPS_RESULT));
            #else
                out_arr[k] = as_ushort(TO_OUTPUT_TYPE(normalized));
            #endif
            } else {
                out_arr[k] = 0u;
            }
        #if HAS_FUSED_OPS
            ++x;
            if (x == OUTPUT_SIZE_X) {
                x = 0u;
                ++y;
            }
        #endif
        }
        _sub_group_block_write_us8((__global ushort*)(output + out_base + yx * FSV),
                                   (ushort8)(out_arr[0], out_arr[1], out_arr[2], out_arr[3],
                                             out_arr[4], out_arr[5], out_arr[6], out_arr[7]));
    }
    for (uint yx = vec_end + sg_id; yx < S; yx += num_sg) {
        if (f < OUTPUT_FEATURE_NUM) {
            const float val = convert_float(input[in_base + yx * FSV + sglid]);
            ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(val - mean_f, alpha_f, bias_f));
        #if HAS_FUSED_OPS
            const uint y = yx / OUTPUT_SIZE_X;
            const uint x = yx - y * OUTPUT_SIZE_X;
            FUSED_OPS;
            output[out_base + yx * FSV + sglid] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
        #else
            output[out_base + yx * FSV + sglid] = TO_OUTPUT_TYPE(normalized);
        #endif
        } else {
            output[out_base + yx * FSV + sglid] = OUTPUT_VAL_ZERO;
        }
    }
#elif INPUT0_TYPE_SIZE == 4 && OUTPUT_TYPE_SIZE == 4 && INPUT0_IS_FP && OUTPUT_IS_FP
    for (uint yx = sg_id * 4u; yx < vec_end; yx += num_sg * 4u) {
        const float4 fv = as_float4(_sub_group_block_read4((const __global uint*)(input + in_base + yx * FSV)));
        const float fv_arr[4] = {fv.s0, fv.s1, fv.s2, fv.s3};
        uint out_arr[4];
    #if HAS_FUSED_OPS
        uint y = yx / OUTPUT_SIZE_X;
        uint x = yx - y * OUTPUT_SIZE_X;
    #endif
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            if (f < OUTPUT_FEATURE_NUM) {
                ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(fv_arr[k] - mean_f, alpha_f, bias_f));
            #if HAS_FUSED_OPS
                FUSED_OPS;
                out_arr[k] = as_uint(TO_OUTPUT_TYPE(FUSED_OPS_RESULT));
            #else
                out_arr[k] = as_uint(TO_OUTPUT_TYPE(normalized));
            #endif
            } else {
                out_arr[k] = 0u;
            }
        #if HAS_FUSED_OPS
            ++x;
            if (x == OUTPUT_SIZE_X) {
                x = 0u;
                ++y;
            }
        #endif
        }
        _sub_group_block_write4((__global uint*)(output + out_base + yx * FSV),
                                (uint4)(out_arr[0], out_arr[1], out_arr[2], out_arr[3]));
    }
    for (uint yx = vec_end + sg_id; yx < S; yx += num_sg) {
        if (f < OUTPUT_FEATURE_NUM) {
            const float val = input[in_base + yx * FSV + sglid];
            ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(val - mean_f, alpha_f, bias_f));
        #if HAS_FUSED_OPS
            const uint y = yx / OUTPUT_SIZE_X;
            const uint x = yx - y * OUTPUT_SIZE_X;
            FUSED_OPS;
            output[out_base + yx * FSV + sglid] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
        #else
            output[out_base + yx * FSV + sglid] = TO_OUTPUT_TYPE(normalized);
        #endif
        } else {
            output[out_base + yx * FSV + sglid] = OUTPUT_VAL_ZERO;
        }
    }
#else
    for (uint yx = sg_id; yx < S; yx += num_sg) {
        if (f < OUTPUT_FEATURE_NUM) {
            const float val = convert_float(input[in_base + yx * FSV + sglid]);
            ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(val - mean_f, alpha_f, bias_f));
        #if HAS_FUSED_OPS
            const uint y = yx / OUTPUT_SIZE_X;
            const uint x = yx - y * OUTPUT_SIZE_X;
            FUSED_OPS;
            output[out_base + yx * FSV + sglid] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
        #else
            output[out_base + yx * FSV + sglid] = TO_OUTPUT_TYPE(normalized);
        #endif
        } else {
            output[out_base + yx * FSV + sglid] = OUTPUT_VAL_ZERO;
        }
    }
#endif
}
#elif GROUP_NORM_KERNEL_FEATURE_MEAN_SQR_MEAN
REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(calc_mean_sqr_mean_per_feature)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input,
    __global ACCUMULATOR_TYPE* restrict partial_sum,
    __global ACCUMULATOR_TYPE* restrict partial_sqr,
    const uint num_tiles
) {
    const uint sglid = get_sub_group_local_id();
    const uint sg_id = get_sub_group_id();
    const uint num_sg = LWS0 / FSV;
    const uint num_f_blocks = (INPUT0_FEATURE_NUM + FSV - 1u) / FSV;
    const uint data_set_idx = get_global_id(1);
    const uint b = data_set_idx / num_f_blocks;
    const uint f_base = (data_set_idx % num_f_blocks) * FSV;
    const uint f = f_base + sglid;
    const uint tile_id = get_global_id(2);
    const uint S = INPUT0_SIZE_Y * INPUT0_SIZE_X;

    if (b >= INPUT0_BATCH_NUM || S == 0u) {
        return;
    }

    const uint tile_span = (((S + num_tiles - 1u) / num_tiles) + 7u) & ~7u;
    const uint yx_start = min(tile_id * tile_span, S);
    const uint yx_end = min(yx_start + tile_span, S);

    const bool has_spatial_pad = (INPUT0_PAD_BEFORE_SIZE_Y != 0) || (INPUT0_PAD_AFTER_SIZE_Y != 0) ||
                                 (INPUT0_PAD_BEFORE_SIZE_X != 0) || (INPUT0_PAD_AFTER_SIZE_X != 0);

    float sum = 0.0f;
    float sqr_sum = 0.0f;

    if (!has_spatial_pad) {
        const uint base_off = INPUT0_GET_INDEX(b, f_base, 0, 0);
#if INPUT0_TYPE_SIZE == 2 && INPUT0_IS_FP
        const uint yx_vec_end = yx_start + ((yx_end - yx_start) & ~7u);
        for (uint yx = yx_start + sg_id * 8u; yx < yx_vec_end; yx += num_sg * 8u) {
            const half8 hv = as_half8(_sub_group_block_read_us8((const __global ushort*)(input + base_off + yx * FSV)));
            const float4 f0 = convert_float4(hv.lo);
            const float4 f1 = convert_float4(hv.hi);
            sum += (f0.s0 + f0.s1) + (f0.s2 + f0.s3) + (f1.s0 + f1.s1) + (f1.s2 + f1.s3);
            sqr_sum = fma(f0.s0, f0.s0, sqr_sum);
            sqr_sum = fma(f0.s1, f0.s1, sqr_sum);
            sqr_sum = fma(f0.s2, f0.s2, sqr_sum);
            sqr_sum = fma(f0.s3, f0.s3, sqr_sum);
            sqr_sum = fma(f1.s0, f1.s0, sqr_sum);
            sqr_sum = fma(f1.s1, f1.s1, sqr_sum);
            sqr_sum = fma(f1.s2, f1.s2, sqr_sum);
            sqr_sum = fma(f1.s3, f1.s3, sqr_sum);
        }
        for (uint yx = yx_vec_end + sg_id; yx < yx_end; yx += num_sg) {
            const float v = convert_float(input[base_off + yx * FSV + sglid]);
            sum += v;
            sqr_sum = fma(v, v, sqr_sum);
        }
#elif INPUT0_TYPE_SIZE == 4 && INPUT0_IS_FP
        const uint yx_vec_end = yx_start + ((yx_end - yx_start) & ~3u);
        for (uint yx = yx_start + sg_id * 4u; yx < yx_vec_end; yx += num_sg * 4u) {
            const float4 fv = as_float4(_sub_group_block_read4((const __global uint*)(input + base_off + yx * FSV)));
            sum += (fv.s0 + fv.s1) + (fv.s2 + fv.s3);
            sqr_sum = fma(fv.s0, fv.s0, sqr_sum);
            sqr_sum = fma(fv.s1, fv.s1, sqr_sum);
            sqr_sum = fma(fv.s2, fv.s2, sqr_sum);
            sqr_sum = fma(fv.s3, fv.s3, sqr_sum);
        }
        for (uint yx = yx_vec_end + sg_id; yx < yx_end; yx += num_sg) {
            const float v = input[base_off + yx * FSV + sglid];
            sum += v;
            sqr_sum = fma(v, v, sqr_sum);
        }
#else
        for (uint yx = yx_start + sg_id; yx < yx_end; yx += num_sg) {
            const float v = convert_float(input[base_off + yx * FSV + sglid]);
            sum += v;
            sqr_sum = fma(v, v, sqr_sum);
        }
#endif
    } else {
        for (uint yx = yx_start + sg_id; yx < yx_end; yx += num_sg) {
            const uint y = yx / INPUT0_SIZE_X;
            const uint x = yx - y * INPUT0_SIZE_X;
            const float v = convert_float(input[INPUT0_GET_INDEX(b, f_base, y, x) + sglid]);
            sum += v;
            sqr_sum = fma(v, v, sqr_sum);
        }
    }

    __local float slm_sum[SLM_SIZE];
    __local float slm_sqr[SLM_SIZE];
    if (num_sg > 1u) {
        slm_sum[sg_id * FSV + sglid] = sum;
        slm_sqr[sg_id * FSV + sglid] = sqr_sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0u && f < INPUT0_FEATURE_NUM) {
            float s0 = 0.0f;
            float s1 = 0.0f;
            for (uint k = 0u; k < num_sg; ++k) {
                s0 += slm_sum[k * FSV + sglid];
                s1 += slm_sqr[k * FSV + sglid];
            }
            const uint p_idx = (b * INPUT0_FEATURE_NUM + f) * num_tiles + tile_id;
            partial_sum[p_idx] = s0;
            partial_sqr[p_idx] = s1;
        }
    } else if (f < INPUT0_FEATURE_NUM) {
        const uint p_idx = (b * INPUT0_FEATURE_NUM + f) * num_tiles + tile_id;
        partial_sum[p_idx] = sum;
        partial_sqr[p_idx] = sqr_sum;
    }
}
#elif GROUP_NORM_KERNEL_GROUP_MEAN_VARIANCE
REQD_SUB_GROUP_SIZE(SIMD)
KERNEL(calc_mean_variance_per_group)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global ACCUMULATOR_TYPE* partial_sum,
    const __global ACCUMULATOR_TYPE* partial_sqr,
    __global ACCUMULATOR_TYPE* restrict final_mean,
    __global ACCUMULATOR_TYPE* restrict final_inv_std,
    const uint num_tiles
) {
    const uint lid = get_local_id(0);
    const uint sglid = get_sub_group_local_id();
    const uint sg_id = get_sub_group_id();
    const uint num_sg = LWS0 / FSV;
    const uint bg = get_global_id(1);
    const uint b = bg / NUM_GROUPS;
    const uint g = bg % NUM_GROUPS;
    const uint S = OUTPUT_SIZE_Y * OUTPUT_SIZE_X;

    if (b >= OUTPUT_BATCH_NUM || S == 0u) {
        return;
    }

    const uint group_size = OUTPUT_FEATURE_NUM / NUM_GROUPS;
    const uint f_group_start = g * group_size;
    const uint total_partials = group_size * num_tiles;
    const uint base = (b * OUTPUT_FEATURE_NUM + f_group_start) * num_tiles;

    float sum = 0.0f;
    float sqr = 0.0f;
    for (uint i = lid; i < total_partials; i += LWS0) {
        sum += partial_sum[base + i];
        sqr += partial_sqr[base + i];
    }

    sum = sub_group_reduce_add(sum);
    sqr = sub_group_reduce_add(sqr);

    __local float slm_red[32];
    __local float slm_mv[2];
    float mean = 0.0f;
    float inv_std = 0.0f;

    if (num_sg > 1u) {
        if (sglid == 0u) {
            slm_red[sg_id] = sum;
            slm_red[16u + sg_id] = sqr;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg_id == 0u) {
            float s0 = (sglid < num_sg) ? slm_red[sglid] : 0.0f;
            float s1 = (sglid < num_sg) ? slm_red[16u + sglid] : 0.0f;
            s0 = sub_group_reduce_add(s0);
            s1 = sub_group_reduce_add(s1);
            if (sglid == 0u) {
                const float inv_count = 1.0f / ((float)S * (float)group_size);
                const float m = s0 * inv_count;
                const float var = fma(-m, m, s1 * inv_count);
                slm_mv[0] = m;
                slm_mv[1] = native_rsqrt(fmax(var, 0.0f) + (float)EPSILON);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        mean = slm_mv[0];
        inv_std = slm_mv[1];
    } else {
        const float inv_count = 1.0f / ((float)S * (float)group_size);
        mean = sum * inv_count;
        const float var = fma(-mean, mean, sqr * inv_count);
        inv_std = native_rsqrt(fmax(var, 0.0f) + (float)EPSILON);
    }

    for (uint c = lid; c < group_size; c += LWS0) {
        const uint bf = b * OUTPUT_FEATURE_NUM + f_group_start + c;
        final_mean[bf] = mean;
        final_inv_std[bf] = inv_std;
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
    const __global ACCUMULATOR_TYPE* final_mean,
    const __global ACCUMULATOR_TYPE* final_inv_std
) {
    const uint sglid = get_sub_group_local_id();
    const uint chunk_idx = get_group_id(0) * (LWS0 / FSV) + get_sub_group_id();
    const uint yx_base = chunk_idx * 8u;
    const uint S = OUTPUT_SIZE_Y * OUTPUT_SIZE_X;

    if (yx_base >= S) {
        return;
    }

    const uint num_f_blocks = (OUTPUT_FEATURE_NUM + FSV - 1u) / FSV;
    const uint data_set_idx = get_global_id(1);
    const uint b = data_set_idx / num_f_blocks;
    if (b >= OUTPUT_BATCH_NUM) {
        return;
    }
    const uint f_base = (data_set_idx % num_f_blocks) * FSV;
    const uint f = f_base + sglid;

    float mean_f = 0.0f;
    float alpha_f = 0.0f;
    float bias_f = 0.0f;
    if (f < OUTPUT_FEATURE_NUM) {
        const uint bf = b * OUTPUT_FEATURE_NUM + f;
        mean_f = final_mean[bf];
        alpha_f = final_inv_std[bf] * convert_float(scale[f]);
        bias_f = convert_float(bias[f]);
    }

#ifdef OUTPUT_LAYOUT_B_FS_YX_FSV16
    const bool no_spatial_pad = (INPUT0_PAD_BEFORE_SIZE_Y == 0) && (INPUT0_PAD_AFTER_SIZE_Y == 0) &&
                                (INPUT0_PAD_BEFORE_SIZE_X == 0) && (INPUT0_PAD_AFTER_SIZE_X == 0) &&
                                (OUTPUT_PAD_BEFORE_SIZE_Y == 0) && (OUTPUT_PAD_AFTER_SIZE_Y == 0) &&
                                (OUTPUT_PAD_BEFORE_SIZE_X == 0) && (OUTPUT_PAD_AFTER_SIZE_X == 0) &&
                                ((OUTPUT_PAD_BEFORE_FEATURE_NUM & 15u) == 0u);
    const bool can_vec8 = no_spatial_pad && (yx_base + 8u <= S);

    if (can_vec8) {
    #if INPUT0_TYPE_SIZE == 2 && OUTPUT_TYPE_SIZE == 2 && INPUT0_IS_FP && OUTPUT_IS_FP
        const uint in_base = INPUT0_GET_INDEX(b, f_base, 0, 0);
        const uint out_base = OUTPUT_GET_INDEX(b, f_base, 0, 0);
        const half8 hv = as_half8(_sub_group_block_read_us8((const __global ushort*)(input + in_base + yx_base * FSV)));
        const half hv_arr[8] = {hv.s0, hv.s1, hv.s2, hv.s3, hv.s4, hv.s5, hv.s6, hv.s7};
        ushort out_arr[8];
        #if HAS_FUSED_OPS
        uint y = yx_base / OUTPUT_SIZE_X;
        uint x = yx_base - y * OUTPUT_SIZE_X;
        #endif
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            if (f < OUTPUT_FEATURE_NUM) {
                ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(convert_float(hv_arr[k]) - mean_f, alpha_f, bias_f));
            #if HAS_FUSED_OPS
                FUSED_OPS;
                out_arr[k] = as_ushort(TO_OUTPUT_TYPE(FUSED_OPS_RESULT));
            #else
                out_arr[k] = as_ushort(TO_OUTPUT_TYPE(normalized));
            #endif
            } else {
                out_arr[k] = 0u;
            }
            #if HAS_FUSED_OPS
            ++x;
            if (x == OUTPUT_SIZE_X) {
                x = 0u;
                ++y;
            }
            #endif
        }
        _sub_group_block_write_us8((__global ushort*)(output + out_base + yx_base * FSV),
                                   (ushort8)(out_arr[0], out_arr[1], out_arr[2], out_arr[3],
                                             out_arr[4], out_arr[5], out_arr[6], out_arr[7]));
        return;
    #elif INPUT0_TYPE_SIZE == 4 && OUTPUT_TYPE_SIZE == 4 && INPUT0_IS_FP && OUTPUT_IS_FP
        const uint in_base = INPUT0_GET_INDEX(b, f_base, 0, 0);
        const uint out_base = OUTPUT_GET_INDEX(b, f_base, 0, 0);
        #if HAS_FUSED_OPS
        uint y = yx_base / OUTPUT_SIZE_X;
        uint x = yx_base - y * OUTPUT_SIZE_X;
        #endif
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            const uint yx_sub = yx_base + half_idx * 4u;
            const float4 fv = as_float4(_sub_group_block_read4((const __global uint*)(input + in_base + yx_sub * FSV)));
            const float fv_arr[4] = {fv.s0, fv.s1, fv.s2, fv.s3};
            uint out_arr[4];
            #pragma unroll
            for (uint k = 0u; k < 4u; ++k) {
                if (f < OUTPUT_FEATURE_NUM) {
                    ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(fv_arr[k] - mean_f, alpha_f, bias_f));
                #if HAS_FUSED_OPS
                    FUSED_OPS;
                    out_arr[k] = as_uint(TO_OUTPUT_TYPE(FUSED_OPS_RESULT));
                #else
                    out_arr[k] = as_uint(TO_OUTPUT_TYPE(normalized));
                #endif
                } else {
                    out_arr[k] = 0u;
                }
                #if HAS_FUSED_OPS
                ++x;
                if (x == OUTPUT_SIZE_X) {
                    x = 0u;
                    ++y;
                }
                #endif
            }
            _sub_group_block_write4((__global uint*)(output + out_base + yx_sub * FSV),
                                    (uint4)(out_arr[0], out_arr[1], out_arr[2], out_arr[3]));
        }
        return;
    #endif
    }

    const uint count = min(8u, S - yx_base);
    uint y = yx_base / OUTPUT_SIZE_X;
    uint x = yx_base - y * OUTPUT_SIZE_X;
    for (uint k = 0u; k < count; ++k) {
        const uint out_idx = OUTPUT_GET_INDEX(b, f, y, x);
        if (f < OUTPUT_FEATURE_NUM) {
            const uint in_idx = INPUT0_GET_INDEX(b, f, y, x);
            ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(convert_float(input[in_idx]) - mean_f, alpha_f, bias_f));
        #if HAS_FUSED_OPS
            FUSED_OPS;
            output[out_idx] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
        #else
            output[out_idx] = TO_OUTPUT_TYPE(normalized);
        #endif
        } else {
            output[out_idx] = OUTPUT_VAL_ZERO;
        }
        ++x;
        if (x == OUTPUT_SIZE_X) {
            x = 0u;
            ++y;
        }
    }
#else
    if (f < OUTPUT_FEATURE_NUM) {
        const uint count = min(8u, S - yx_base);
        uint y = yx_base / OUTPUT_SIZE_X;
        uint x = yx_base - y * OUTPUT_SIZE_X;
        for (uint k = 0u; k < count; ++k) {
            const uint in_idx = INPUT0_GET_INDEX(b, f, y, x);
            const uint out_idx = OUTPUT_GET_INDEX(b, f, y, x);
            ACTIVATION_TYPE normalized = TO_ACTIVATION_TYPE(fma(convert_float(input[in_idx]) - mean_f, alpha_f, bias_f));
        #if HAS_FUSED_OPS
            FUSED_OPS;
            output[out_idx] = TO_OUTPUT_TYPE(FUSED_OPS_RESULT);
        #else
            output[out_idx] = TO_OUTPUT_TYPE(normalized);
        #endif
            ++x;
            if (x == OUTPUT_SIZE_X) {
                x = 0u;
                ++y;
            }
        }
    }
#endif
}
#endif
