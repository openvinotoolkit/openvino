// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#include "include/batch_headers/common.cl"
#include "include/batch_headers/fetch_data.cl"

KERNEL(recurrent_conv_cache_replay)(OPTIONAL_SHAPE_INFO_ARG
    const __global INPUT0_TYPE* input, const __global INPUT1_TYPE* weights, const __global INPUT2_TYPE* history,
    const __global INPUT3_TYPE* counts, const __global INPUT4_TYPE* commit_live,
    __global OUTPUT_TYPE* output, __global OUTPUT1_TYPE* next_history, int B, int T, int P) {
    const int channels = INPUT0_SIZE_X;
    const size_t local_size = get_local_size(0);
    const size_t group = get_group_id(0);
    const size_t lane = get_local_id(0);
    const size_t outputs = (size_t)B * T * channels;
    const size_t output_groups = (outputs + local_size - 1) / local_size;
#define READ_COLUMN(column, channel) ((column) < HISTORY ? \
    convert_float(history[INPUT2_GET_INDEX(0,b,replay + (column),channel)]) : \
    convert_float(input[INPUT0_GET_INDEX(0,b,(column) - HISTORY,channel)]))
    if (group < output_groups) {
        const size_t index = group * local_size + lane;
        if (index >= outputs) return;
        const int c = index % channels, t = (index / channels) % T, b = index / ((size_t)T * channels);
        const int replay = (int)clamp((long)counts[INPUT3_OFFSET + b], (long)0, (long)P);
        float sum = 0.0f;
        for (int j = 0; j <= HISTORY; ++j)
            sum = fma(READ_COLUMN(t + j, c), convert_float(weights[INPUT1_GET_INDEX(0,0,c,j)]), sum);
        output[OUTPUT_GET_INDEX(0,b,t,c)] = TO_OUTPUT_TYPE(sum);
    } else {
        const size_t index = (group - output_groups) * local_size + lane;
        if (index >= (size_t)B * HISTORY * channels) return;
        const int c = index % channels, h = (index / channels) % HISTORY, b = index / ((size_t)HISTORY * channels);
        const int replay = (int)clamp((long)counts[INPUT3_OFFSET + b], (long)0, (long)P);
        const int column = h + (commit_live[INPUT4_OFFSET] ? T : 0);
        next_history[OUTPUT1_GET_INDEX(0,b,h,c)] = READ_COLUMN(column, c);
    }
#undef READ_COLUMN
}
