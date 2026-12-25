#pragma OPENCL EXTENSION cl_khr_fp16 : enable

__attribute__((reqd_work_group_size(GGUF_DQ_WG, 1, 1)))
__kernel void gguf_activation_quantize(const __global half* activation,
                                       __global char* quantized,
                                       __global half* scales) {
    const size_t group = get_group_id(0);
    const size_t row = get_global_id(1);
    const uint lane = get_local_id(0);
    const size_t offset = row * GGUF_DQ_WIDTH + group * GGUF_DQ_GROUP;
    const __global half* input = activation + offset;
    __global char* output = quantized + offset;
    __local half maxima[GGUF_DQ_WG];
    half maximum = (half)0.003f;
#if GGUF_DQ_GROUP % (GGUF_DQ_WG * 8) == 0
    for (uint index = lane * 8; index < GGUF_DQ_GROUP; index += GGUF_DQ_WG * 8) {
        const half8 values = fabs(vload8(0, input + index));
        const half4 pair = fmax(values.lo, values.hi);
        maximum = fmax(maximum, fmax(fmax(pair.s0, pair.s1), fmax(pair.s2, pair.s3)));
    }
#else
    for (uint index = lane; index < GGUF_DQ_GROUP; index += GGUF_DQ_WG)
        maximum = fmax(maximum, fabs(input[index]));
#endif
    maxima[lane] = maximum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint step = GGUF_DQ_WG / 2; step > 0; step /= 2) {
        if (lane < step)
            maxima[lane] = fmax(maxima[lane], maxima[lane + step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const float inverse = (float)convert_half_rte(127.0f / (float)maxima[0]);
#if GGUF_DQ_GROUP % (GGUF_DQ_WG * 8) == 0
    for (uint index = lane * 8; index < GGUF_DQ_GROUP; index += GGUF_DQ_WG * 8) {
        const float8 values = convert_float8(vload8(0, input + index));
        vstore8(convert_char8_sat_rte(values * inverse), 0, output + index);
    }
#else
    for (uint index = lane; index < GGUF_DQ_GROUP; index += GGUF_DQ_WG)
        output[index] = convert_char_sat_rte((float)input[index] * inverse);
#endif
    if (lane == 0)
        scales[row * (GGUF_DQ_WIDTH / GGUF_DQ_GROUP) + group] = convert_half_rte(1.0f / inverse);
}