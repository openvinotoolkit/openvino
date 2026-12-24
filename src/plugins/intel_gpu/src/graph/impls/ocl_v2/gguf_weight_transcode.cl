#pragma OPENCL EXTENSION cl_khr_fp16 : enable

inline float gguf_transcode_load_f16(const __global uchar* source) {
    return as_half((ushort)((ushort)source[0] | ((ushort)source[1] << 8)));
}

#ifdef GGUF_SHUFFLED
inline uchar gguf_transcode_plane_byte(const __global uchar* plane, size_t channel, uint index) {
    return plane[(index / 4) * 64 + channel * 4 + index % 4];
}

__kernel void gguf_weight_transcode(const __global uchar* source, __global half* weights, ulong blocks_per_row) {
    const size_t block = get_global_id(0);
    const size_t blocks = get_global_size(0);
    const size_t row = block / blocks_per_row;
    const size_t channel = row % 16;
    const size_t entry = (row / 16) * blocks_per_row + block % blocks_per_row;
    __global half* output = weights + block * 256;
#if defined(GGUF_Q8_0)
    const __global uchar* quants = source + entry * 16 * 256;
    const __global uchar* scales = source + blocks * 256 + entry * 16 * 16;
    for (uint group = 0; group < 8; ++group) {
        const float d = gguf_transcode_load_f16(scales + group * 32 + channel * 2);
        for (uint lane = 0; lane < 32; ++lane) {
            const uint index = group * 32 + lane;
            output[index] = convert_half_rte(d * as_char(gguf_transcode_plane_byte(quants, channel, index)));
        }
    }
#elif defined(GGUF_Q6_K)
    const __global uchar* low = source + entry * 16 * 128;
    const __global uchar* high = source + blocks * 128 + entry * 16 * 64;
    const __global uchar* scales = source + blocks * 192 + entry * 16 * 16;
    const float d = gguf_transcode_load_f16(source + blocks * 208 + entry * 32 + channel * 2);
    for (uint group = 0; group < 16; ++group) {
        const float scaled_d = d * as_char(scales[group * 16 + channel]);
        for (uint lane = 0; lane < 16; ++lane) {
            const uint index = group * 16 + lane;
            const uint lo = gguf_transcode_plane_byte(low, channel, index / 32 * 16 + lane);
            const uint hi = gguf_transcode_plane_byte(high, channel, group * 4 + lane % 4);
            const int quant = (int)(((lo >> (4 * (group % 2))) & 15) | (((hi >> (2 * (lane / 4))) & 3) << 4)) - 32;
            output[index] = convert_half_rte(scaled_d * quant);
        }
    }
#else
    const __global uchar* low = source + entry * 16 * 128;
#ifdef GGUF_Q5_K
    const __global uchar* high = source + blocks * 128 + entry * 16 * 32;
    const __global uchar* metadata = source + blocks * 160 + entry * 16 * 16;
#else
    const __global uchar* metadata = source + blocks * 128 + entry * 16 * 16;
#endif
    const float d = gguf_transcode_load_f16(metadata + 192 + channel * 2);
    const float dmin = gguf_transcode_load_f16(metadata + 224 + channel * 2);
    for (uint group = 0; group < 8; ++group) {
        const uint scale_shift = 4 * (group % 2);
        const uint upper_shift = 2 * (group % 4);
        const uint scale = ((metadata[channel * 4 + group / 2] >> scale_shift) & 15) |
                           (((metadata[128 + channel * 2 + group / 4] >> upper_shift) & 3) << 4);
        const uint minimum = ((metadata[64 + channel * 4 + group / 2] >> scale_shift) & 15) |
                             (((metadata[160 + channel * 2 + group / 4] >> upper_shift) & 3) << 4);
        const float scaled_d = d * scale;
        const float scaled_min = dmin * minimum;
        for (uint lane = 0; lane < 32; ++lane) {
            const uint lo = gguf_transcode_plane_byte(low, channel, group * 16 + lane % 16);
            uint quant = (lo >> (4 * (lane / 16))) & 15;
#ifdef GGUF_Q5_K
            const uint hi = gguf_transcode_plane_byte(high, channel, group * 4 + lane % 4);
            quant |= ((hi >> (lane / 4)) & 1) << 4;
#endif
            output[group * 32 + lane] = convert_half_rte(scaled_d * quant - scaled_min);
        }
    }
#endif
}
#else
__kernel void gguf_weight_transcode(const __global uchar* source, __global half* weights) {
    const size_t block = get_global_id(0);
    const __global uchar* packed = source + block * GGUF_BLOCK_BYTES;
    __global half* output = weights + block * GGUF_BLOCK_ELEMS;
#if defined(GGUF_Q4_K) || defined(GGUF_Q5_K)
    const float d = gguf_transcode_load_f16(packed);
    const float dmin = gguf_transcode_load_f16(packed + 2);
    const __global uchar* scales = packed + 4;
#ifdef GGUF_Q5_K
    const __global uchar* high_bits = packed + 16;
    const __global uchar* quants = packed + 48;
#else
    const __global uchar* quants = packed + 16;
#endif
    for (uint group = 0; group < 8; ++group) {
        const uint scale = group < 4 ? scales[group] & 63 : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
        const uint min = group < 4 ? scales[group + 4] & 63 : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        const float scaled_d = d * scale;
        const float scaled_min = dmin * min;
        for (uint lane = 0; lane < 32; ++lane) {
            const uchar byte = quants[(group / 2) * 32 + lane];
            uint quant = (group & 1) ? byte >> 4 : byte & 15;
#ifdef GGUF_Q5_K
            quant |= ((high_bits[lane] >> group) & 1) << 4;
#endif
            output[group * 32 + lane] = convert_half_rte(scaled_d * quant - scaled_min);
        }
    }
#elif defined(GGUF_Q6_K)
    const __global uchar* low = packed;
    const __global uchar* high = packed + 128;
    const __global char* scales = (const __global char*)(packed + 192);
    const float d = gguf_transcode_load_f16(packed + 208);
    for (uint tile = 0; tile < 2; ++tile) {
        for (uint group = 0; group < 4; ++group) {
            for (uint lane = 0; lane < 32; ++lane) {
                const uint low_bits = (low[tile * 64 + (group & 1) * 32 + lane] >> ((group / 2) * 4)) & 15;
                const uint high_bits = (high[tile * 32 + lane] >> (group * 2)) & 3;
                const int quant = (int)(low_bits | (high_bits << 4)) - 32;
                const uint index = tile * 128 + group * 32 + lane;
                output[index] = convert_half_rte(d * scales[index / 16] * quant);
            }
        }
    }
#elif defined(GGUF_Q8_0)
    const float d = gguf_transcode_load_f16(packed);
    const __global char* quants = (const __global char*)(packed + 2);
    for (uint index = 0; index < GGUF_BLOCK_ELEMS; ++index) {
        output[index] = convert_half_rte(d * quants[index]);
    }
#endif
}
#endif