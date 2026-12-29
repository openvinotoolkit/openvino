#if GG_FMT_Q8_0
#define GG_S8_SCALE_ROWS 4
#elif GG_FMT_Q6_K
#define GG_S8_SCALE_ROWS 8
#else
#define GG_S8_SCALE_ROWS 1
#endif
inline void FUNC(stage_s8)(const __global uchar* weights, __local uint* stage, __local float* scales,
                           uint tile, uint group, uint producer, uint lane) {
    const uint channel_group = GG_S8_HALF_TILE ? (producer / 2) % 4 : tile * 8 + producer / 2;
    const uint block = channel_group * (GG_K / 256) + group / 2;
    const uint first = (group % 2) * 4 + (producer % 2) * 2;
#if GG_FMT_Q6_K
    #pragma unroll
    for (uint part = 0; part < 2; ++part) {
        const uint8 raw = FUNC_CALL(gg_fetch)(weights, GG_N * (GG_K / 256), block, first + part);
        uint8 operand;
        #pragma unroll
        for (uint word = 0; word < 8; ++word) {
            const uint chunk = word % 4;
            const uint upper = word < 4 ? raw.s4 : raw.s5;
            const uint codes = ((raw[chunk] >> (word / 4 * 4)) & 0x0f0f0f0f) | (((upper >> (2 * chunk)) & 0x03030303u) << 4);
            operand[word] = as_uint(as_char4(codes) - (char4)(32));
        }
        FUNC_CALL(gg_slm_wr8)(stage + (producer * 2 + part) * 128, lane, operand);
        const uint index = ((producer % 2) * 2 + part) * 256 + producer / 2 * 16 + lane;
        const float base = convert_float(as_half((ushort)raw.s6));
        scales[index] = base * (float)(char)(raw.s7 & 255u);
        scales[index + 128] = base * (float)(char)(raw.s7 >> 8);
    }
#elif GG_FMT_Q8_0
    #pragma unroll
    for (uint part = 0; part < 2; ++part) {
        const uint16 raw = FUNC_CALL(gg_fetch)(weights, GG_N * (GG_K / 256), block, first + part);
        FUNC_CALL(gg_slm_wr8)(stage + (producer * 2 + part) * 128, lane, raw.lo);
        scales[((producer % 2) * 2 + part) * 128 + producer / 2 * 16 + lane] = convert_float(as_half((ushort)raw.s8));
    }
#else
    const GG_RAW_T raw = FUNC_CALL(gg_fetch)(weights, GG_N * (GG_K / 256), block, first);
#if GG_FMT_Q5_K
    const uint4 meta = (uint4)(raw.s5, raw.s6, raw.s7, raw.s8);
    const float max_code = 31.f;
#else
    const uint4 meta = raw.hi;
    const float max_code = 15.f;
#endif
    const float base = convert_float(as_half((ushort)meta.s3));
    const float min_base = convert_float(as_half((ushort)(meta.s3 >> 16)));
    float peak = 0.f;
    #pragma unroll
    for (uint part = 0; part < 4; ++part) {
        const uint shift = ((group % 2) * 4 + part) * 2;
        const float alpha = base * (((meta.s0 >> (shift * 2)) & 15) | (((meta.s2 >> shift) & 3) << 4));
        const float minimum = min_base * (((meta.s1 >> (shift * 2)) & 15) | (((meta.s2 >> (16 + shift)) & 3) << 4));
        peak = fmax(peak, fmax(fabs(minimum), fabs(max_code * alpha - minimum)));
    }
    const float common = peak == 0.f ? 1.f : peak / 127.f;
    if (!(producer & 1)) scales[producer / 2 * 16 + lane] = common;
    const float inverse = 128.f / common;
    #pragma unroll
    for (uint part = 0; part < 2; ++part) {
        const uint subblock = first + part, shift = subblock * 2;
        const uint4 payload = part ? BLOCK_READN(uint, 4, (weights + (ulong)block * 2048 + subblock * 256), 0) : raw.s0123;
    #if GG_FMT_Q5_K
        const uint high_bits = part ? BLOCK_READN(uint, 1, (weights + (ulong)(GG_N * (GG_K / 256)) * 128 + (ulong)block * 512 + subblock * 64), 0) : raw.s4;
    #endif
        const float alpha = base * (((meta.s0 >> (shift * 2)) & 15) | (((meta.s2 >> shift) & 3) << 4));
        const float minimum = min_base * (((meta.s1 >> (shift * 2)) & 15) | (((meta.s2 >> (16 + shift)) & 3) << 4));
        const uint gain = (uint)convert_int_rte(alpha * inverse);
        const uint bias = (convert_uint_rte(16384.f - minimum * inverse) + 64u) * 0x00010001u;
        uint8 operand;
        #pragma unroll
        for (uint word = 0; word < 8; ++word) {
            uint codes = (payload[word % 4] >> (word / 4 * 4)) & 0x0f0f0f0f;
#if GG_FMT_Q5_K
            codes |= ((high_bits >> word) & 0x01010101u) << 4;
#endif
            const uint low = ((codes & 0x001f001f) * gain + bias) >> 7;
            const uint high = (((codes >> 8) & 0x001f001f) * gain + bias) >> 7;
            operand[word] = ((low & 0x00ff00ff) | ((high & 0x00ff00ff) << 8)) ^ 0x80808080;
        }
        FUNC_CALL(gg_slm_wr8)(stage + (producer * 2 + part) * 128, lane, operand);
    }
#endif
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 16, 1)))
#if GG_FMT_Q8_0
KERNEL(fc_gguf_q8_0_s8_gemm)(const __global char* aq, const __global half* sa, const __global uchar* weights,
                             __global half* output, uint rows) {
#elif GG_FMT_Q5_K
KERNEL(fc_gguf_q5k_s8_gemm)(const __global char* aq, const __global half* sa, const __global uchar* weights,
                            __global half* output, uint rows) {
#elif GG_FMT_Q6_K
KERNEL(fc_gguf_q6k_s8_gemm)(const __global char* aq, const __global half* sa, const __global uchar* weights,
                            __global half* output, uint rows) {
#else
KERNEL(fc_gguf_q4k_s8_gemm)(const __global char* aq, const __global half* sa, const __global uchar* weights,
                            __global half* output, uint rows) {
#endif
    const uint lane = get_sub_group_local_id(), producer = get_local_id(1);
    const uint linear = get_group_id(1) * get_num_groups(0) + get_group_id(0);
    const uint base = linear / (8 * get_num_groups(1)) * 8;
    const uint local_index = linear % (8 * get_num_groups(1));
    const uint width = min(8u, (uint)get_num_groups(0) - base);
    const uint tile = base + local_index % width;
    const uint row = local_index / width * 256 + producer / 2 * 32;
    const uint col_tile = producer % 2 * 4;
    __local uint ring[2][32 * 128];
    __local float scales[2][GG_S8_SCALE_ROWS * 128];
    float8 result[4][4] = {0};
    FUNC_CALL(stage_s8)(weights, ring[0], scales[0], tile, 0, producer, lane);
    for (uint group = 0; group < GG_K / 128; ++group) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (group + 1 < GG_K / 128)
            FUNC_CALL(stage_s8)(weights, ring[(group + 1) % 2], scales[(group + 1) % 2], tile, group + 1, producer, lane);
        short8 left_tile[4][4];
        #pragma unroll
        for (uint step = 0; step < 4; ++step)
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void*)aq, GG_K, GG_COMPACT_FULL_ROWS ? GG_COMPACT_FULL_ROWS : rows, GG_K,
                (int2)(group * 64 + step * 16, row), (private ushort*)&left_tile[step][0]);
        #pragma unroll
        for (uint col = 0; col < 4; ++col) {
#if GG_FMT_Q8_0 || GG_FMT_Q6_K
            float8 partial[4] = {0};
            #pragma unroll
            for (uint step = 0; step < 4; ++step) {
                const int8 right = FUNC_CALL(gg_slm_rd8)(ring[group % 2] + ((col_tile + col) * 4 + step) * 128, lane);
#if GG_FMT_Q6_K
                const uint index = step * 256 + (col_tile + col) * 16 + lane;
                const int8 low = (int8)(right.lo, (int4)(0));
                const int8 high = (int8)((int4)(0), right.hi);
                const float low_scale = scales[group % 2][index];
                const float high_scale = scales[group % 2][index + 128];
                #pragma unroll
                for (uint part = 0; part < 4; ++part) {
                    partial[part] += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(left_tile[step][part], low, (int8)(0))) * low_scale;
                    partial[part] += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(left_tile[step][part], high, (int8)(0))) * high_scale;
                }
#else
                const float weight_scale = scales[group % 2][step * 128 + (col_tile + col) * 16 + lane];
                #pragma unroll
                for (uint part = 0; part < 4; ++part)
                    partial[part] += convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(left_tile[step][part], right, (int8)(0))) * weight_scale;
#endif
            }
            const float scale = 1.f;
#else
            int8 partial[4] = {0};
            #pragma unroll
            for (uint step = 0; step < 4; ++step) {
                const int8 right = FUNC_CALL(gg_slm_rd8)(ring[group % 2] + ((col_tile + col) * 4 + step) * 128, lane);
                #pragma unroll
                for (uint part = 0; part < 4; ++part)
                    partial[part] = intel_sub_group_i8_i8_matrix_mad_k32(left_tile[step][part], right, partial[part]);
            }
            const float scale = scales[group % 2][(col_tile + col) * 16 + lane];
#endif
            #pragma unroll
            for (uint part = 0; part < 4; ++part) {
                const uint scale_row = row + part * 8 + (lane & 7);
                const float per_lane = (GG_COMPACT_FULL_ROWS || scale_row < rows) ? sa[scale_row * (GG_K / 128) + group] : 0.f;
                float8 left_scale;
                #pragma unroll
                for (uint offset = 0; offset < 8; ++offset)
                    left_scale[offset] = sub_group_broadcast(per_lane, offset);
                result[part][col] += convert_float8(partial[part]) * (scale * left_scale);
            }
        }
    }
    if (GG_S8_HALF_TILE && col_tile != 0)
        return;
    for (uint part = 0; part < 4; ++part)
        for (uint col = 0; col < 4; ++col)
            for (uint offset = 0; offset < 8; ++offset)
                if (GG_COMPACT_FULL_ROWS || row + part * 8 + offset < rows)
                    output[(row + part * 8 + offset) * GG_N + (tile * 8 + col_tile + col) * 16 + lane] = result[part][col][offset];
}
#undef GG_S8_SCALE_ROWS
