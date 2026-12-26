// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/fetch_data.cl"

// Feature-axis concat for dense channels-last tensors: one work-item copies the channels of one voxel.
// ONE_KERNEL: all inputs are copied by a single launch so every output cache line is written once.

#define vload1(off, p)      (*(p))
#define vstore1(v, off, p)  (*(p) = (v))

#define COPY_CHANNELS(src, src_idx, dst_idx, NUM, VEC)                                  \
    unroll_for (uint f = 0; f < (NUM); f += (VEC))                                      \
        CAT(vstore, VEC)(ACTIVATION(CAT(vload, VEC)(0, (src) + (src_idx) + f), ACTIVATION_PARAMS), 0, output + (dst_idx) + f);

#define IN_IDX(i)   (CAT(CAT(INPUT, i), _OFFSET) + b * CAT(CAT(INPUT, i), _BATCH_PITCH) + s * CAT(CAT(INPUT, i), _FEATURE_NUM))

#if ONE_KERNEL

KERNEL(concatenation_gpu_channels_last)(
    __global INPUT0_TYPE* input0
#if INPUTS_COUNT > 1
    , __global INPUT1_TYPE* input1
#endif
#if INPUTS_COUNT > 2
    , __global INPUT2_TYPE* input2
#endif
#if INPUTS_COUNT > 3
    , __global INPUT3_TYPE* input3
#endif
    , __global OUTPUT_TYPE* output)
{
    const uint s = get_global_id(0);
    const uint b = get_global_id(1);
    const uint out_base = OUTPUT_OFFSET + b * OUTPUT_BATCH_PITCH + s * OUTPUT_FEATURE_NUM;

    COPY_CHANNELS(input0, IN_IDX(0), out_base + OUT_OFFSET_0, INPUT0_FEATURE_NUM, VEC_0)
#if INPUTS_COUNT > 1
    COPY_CHANNELS(input1, IN_IDX(1), out_base + OUT_OFFSET_1, INPUT1_FEATURE_NUM, VEC_1)
#endif
#if INPUTS_COUNT > 2
    COPY_CHANNELS(input2, IN_IDX(2), out_base + OUT_OFFSET_2, INPUT2_FEATURE_NUM, VEC_2)
#endif
#if INPUTS_COUNT > 3
    COPY_CHANNELS(input3, IN_IDX(3), out_base + OUT_OFFSET_3, INPUT3_FEATURE_NUM, VEC_3)
#endif
}

#else

KERNEL(concatenation_gpu_channels_last)(
    __global INPUT0_TYPE* input,
    __global OUTPUT_TYPE* output,
    uint output_offset_in_concat_axis)
{
    const uint s = get_global_id(0);
    const uint b = get_global_id(1);
    const uint out_idx = OUTPUT_OFFSET + b * OUTPUT_BATCH_PITCH + s * OUTPUT_FEATURE_NUM + output_offset_in_concat_axis;

    COPY_CHANNELS(input, IN_IDX(0), out_idx, INPUT0_FEATURE_NUM, VEC_SIZE)
}

#endif

#undef vload1
#undef vstore1
#undef COPY_CHANNELS
#undef IN_IDX
