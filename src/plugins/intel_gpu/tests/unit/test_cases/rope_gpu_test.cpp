// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/rope.hpp>

#include "test_utils.h"

using namespace cldnn;
using namespace ::tests;

// ============================================================================
// BF16/F16 RoPE reference (RotateHalf mode). For BF16 the kernel runs the
// VEC_SIZE==1 path with DECODE_INPUT0_COMPUTE_TYPE decode; for F16 it may run the
// vectorized path, but the math is the same half-rotation.
// Input layout [batch, head, seq, head_size] bfyx (or [batch, seq, head, head_size]
// when input_trans0213). Cos/Sin tables [1, 1, seq, head_size].
// Rotate pairs (i, i + rotary_ndims/2):
//   out[i]        = cos[p, i]        * in[i]        - sin[p, i]        * in[i + half]
//   out[i + half] = cos[p, i + half] * in[i + half] + sin[p, i + half] * in[i]
// (default COS_SIN_TABLE_OFFSET == rotary_ndims/2). Computed in FP32.
// ============================================================================
static void rope_ref(const memory::ptr input, const memory::ptr cos, const memory::ptr sin,
                     memory::ptr output, size_t batch, size_t head_cnt, size_t seq,
                     size_t head_size, size_t rotary_ndims, bool input_trans0213) {
    const size_t half = rotary_ndims / 2;

    cldnn::mem_lock<ov::bfloat16> src_bf16(input, get_test_stream());
    cldnn::mem_lock<ov::float16> src_f16(input, get_test_stream());
    cldnn::mem_lock<float> src_f32(input, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> cosv_bf16(cos, get_test_stream());
    cldnn::mem_lock<ov::float16> cosv_f16(cos, get_test_stream());
    cldnn::mem_lock<float> cosv_f32(cos, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> sinv_bf16(sin, get_test_stream());
    cldnn::mem_lock<ov::float16> sinv_f16(sin, get_test_stream());
    cldnn::mem_lock<float> sinv_f32(sin, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> dst_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> dst_f16(output, get_test_stream());
    cldnn::mem_lock<float> dst_f32(output, get_test_stream());

    auto read_src = [&](size_t i) -> float {
        if (input->get_layout().data_type == data_types::bf16)
            return static_cast<float>(src_bf16[i]);
        if (input->get_layout().data_type == data_types::f16)
            return static_cast<float>(src_f16[i]);
        return src_f32[i];
    };
    auto read_cos = [&](size_t i) -> float {
        if (cos->get_layout().data_type == data_types::bf16)
            return static_cast<float>(cosv_bf16[i]);
        if (cos->get_layout().data_type == data_types::f16)
            return static_cast<float>(cosv_f16[i]);
        return cosv_f32[i];
    };
    auto read_sin = [&](size_t i) -> float {
        if (sin->get_layout().data_type == data_types::bf16)
            return static_cast<float>(sinv_bf16[i]);
        if (sin->get_layout().data_type == data_types::f16)
            return static_cast<float>(sinv_f16[i]);
        return sinv_f32[i];
    };
    auto write_dst = [&](size_t i, float v) {
        if (output->get_layout().data_type == data_types::bf16)
            dst_bf16[i] = ov::bfloat16(v);
        else if (output->get_layout().data_type == data_types::f16)
            dst_f16[i] = ov::float16(v);
        else
            dst_f32[i] = v;
    };

    auto out_off = [&](size_t b, size_t h, size_t p, size_t x) {
        return b * head_cnt * seq * head_size + h * seq * head_size + p * head_size + x;
    };
    auto cos_off = [&](size_t p, size_t x) { return p * rotary_ndims + x; };

    for (size_t b = 0; b < batch; ++b) {
        for (size_t h = 0; h < head_cnt; ++h) {
            for (size_t p = 0; p < seq; ++p) {
                size_t base_out = out_off(b, h, p, 0);
                size_t base_in;
                if (input_trans0213) {
                    // input [batch, seq, head, head_size] bfyx: b=b, f=seq, y=head, x=head_size
                    base_in = b * seq * head_cnt * head_size + p * head_cnt * head_size + h * head_size;
                } else {
                    base_in = base_out;
                }
                for (size_t i = 0; i < half; ++i) {
                    float in1 = read_src(base_in + i);
                    float in2 = read_src(base_in + half + i);
                    float c1 = read_cos(cos_off(p, i));
                    float s1 = read_sin(cos_off(p, i));
                    float c2 = read_cos(cos_off(p, half + i));
                    float s2 = read_sin(cos_off(p, half + i));
                    write_dst(base_out + i, c1 * in1 - s1 * in2);
                    write_dst(base_out + half + i, c2 * in2 + s2 * in1);
                }
                for (size_t i = rotary_ndims; i < head_size; ++i) {
                    write_dst(base_out + i, read_src(base_in + i));
                }
            }
        }
    }
}

// ============================================================================
// BF16/F16 RoPE reference (interleaved mode, config.is_interleaved). Cos/Sin are
// per-element tables with the same layout as input/output
// [batch, head, seq, head_size] bfyx. Rotate adjacent pairs (i, i + 1):
//   out[i]   = cos[i]   * in[i]   - sin[i]   * in[i + 1]
//   out[i+1] = cos[i+1] * in[i+1] + sin[i+1] * in[i]
// Elements at/above rotary_ndims are copied as-is. Computed in FP32.
// ============================================================================
static void rope_interleaved_ref(const memory::ptr input, const memory::ptr cos, const memory::ptr sin,
                                 memory::ptr output, size_t batch, size_t head_cnt, size_t seq,
                                 size_t head_size, size_t rotary_ndims) {
    cldnn::mem_lock<ov::bfloat16> src_bf16(input, get_test_stream());
    cldnn::mem_lock<ov::float16> src_f16(input, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> cosv_bf16(cos, get_test_stream());
    cldnn::mem_lock<ov::float16> cosv_f16(cos, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> sinv_bf16(sin, get_test_stream());
    cldnn::mem_lock<ov::float16> sinv_f16(sin, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> dst_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> dst_f16(output, get_test_stream());

    auto read_src = [&](size_t i) -> float {
        if (input->get_layout().data_type == data_types::bf16)
            return static_cast<float>(src_bf16[i]);
        else
            return static_cast<float>(src_f16[i]);
    };
    auto read_cos = [&](size_t i) -> float {
        if (cos->get_layout().data_type == data_types::bf16)
            return static_cast<float>(cosv_bf16[i]);
        else
            return static_cast<float>(cosv_f16[i]);
    };
    auto read_sin = [&](size_t i) -> float {
        if (sin->get_layout().data_type == data_types::bf16)
            return static_cast<float>(sinv_bf16[i]);
        else
            return static_cast<float>(sinv_f16[i]);
    };
    auto write_dst = [&](size_t i, float v) {
        if (output->get_layout().data_type == data_types::bf16)
            dst_bf16[i] = ov::bfloat16(v);
        else
            dst_f16[i] = ov::float16(v);
    };

    for (size_t b = 0; b < batch; ++b) {
        for (size_t h = 0; h < head_cnt; ++h) {
            for (size_t p = 0; p < seq; ++p) {
                const size_t base = b * head_cnt * seq * head_size + h * seq * head_size + p * head_size;
                for (size_t i = 0; i < rotary_ndims; i += 2) {
                    float in1 = read_src(base + i);
                    float in2 = read_src(base + i + 1);
                    write_dst(base + i, read_cos(base + i) * in1 - read_sin(base + i) * in2);
                    write_dst(base + i + 1, read_cos(base + i + 1) * in2 + read_sin(base + i + 1) * in1);
                }
                for (size_t i = rotary_ndims; i < head_size; ++i) {
                    write_dst(base + i, read_src(base + i));
                }
            }
        }
    }
}

static void rope_interleaved_input_ref(const memory::ptr input,
                                       const memory::ptr cos,
                                       const memory::ptr sin,
                                       memory::ptr output,
                                       size_t batch,
                                       size_t head_cnt,
                                       size_t seq,
                                       size_t head_size,
                                       size_t rotary_ndims,
                                       bool is_bshd = false) {
    const size_t half = rotary_ndims / 2;

    cldnn::mem_lock<ov::bfloat16> src_bf16(input, get_test_stream());
    cldnn::mem_lock<ov::float16> src_f16(input, get_test_stream());
    cldnn::mem_lock<float> src_f32(input, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> cosv_bf16(cos, get_test_stream());
    cldnn::mem_lock<ov::float16> cosv_f16(cos, get_test_stream());
    cldnn::mem_lock<float> cosv_f32(cos, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> sinv_bf16(sin, get_test_stream());
    cldnn::mem_lock<ov::float16> sinv_f16(sin, get_test_stream());
    cldnn::mem_lock<float> sinv_f32(sin, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> dst_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> dst_f16(output, get_test_stream());
    cldnn::mem_lock<float> dst_f32(output, get_test_stream());

    auto read = [](auto& bf16, auto& f16, auto& f32, data_types dt, size_t index) {
        if (dt == data_types::bf16)
            return static_cast<float>(bf16[index]);
        if (dt == data_types::f16)
            return static_cast<float>(f16[index]);
        return f32[index];
    };
    const auto data_type = input->get_layout().data_type;

    for (size_t b = 0; b < batch; ++b) {
        for (size_t h = 0; h < head_cnt; ++h) {
            for (size_t p = 0; p < seq; ++p) {
                const size_t base = is_bshd ? ((b * seq + p) * head_cnt + h) * head_size : ((b * head_cnt + h) * seq + p) * head_size;
                for (size_t i = 0; i < half; ++i) {
                    const float even = read(src_bf16, src_f16, src_f32, data_type, base + 2 * i);
                    const float odd = read(src_bf16, src_f16, src_f32, data_type, base + 2 * i + 1);
                    const float out1 = read(cosv_bf16, cosv_f16, cosv_f32, data_type, p * head_size + i) * even -
                                       read(sinv_bf16, sinv_f16, sinv_f32, data_type, p * head_size + i) * odd;
                    const float out2 = read(cosv_bf16, cosv_f16, cosv_f32, data_type, p * head_size + half + i) * odd +
                                       read(sinv_bf16, sinv_f16, sinv_f32, data_type, p * head_size + half + i) * even;
                    if (data_type == data_types::bf16) {
                        dst_bf16[base + i] = ov::bfloat16(out1);
                        dst_bf16[base + half + i] = ov::bfloat16(out2);
                    } else if (data_type == data_types::f16) {
                        dst_f16[base + i] = ov::float16(out1);
                        dst_f16[base + half + i] = ov::float16(out2);
                    } else {
                        dst_f32[base + i] = out1;
                        dst_f32[base + half + i] = out2;
                    }
                }
            }
        }
    }
}

// ============================================================================
// BF16/F16 RoPE reference (QWEN per-head mode, config.is_qwen). Input
// [batch, seq, head_cnt*head_size] bfyx, per-head cos/sin tables
// [batch, seq, head, head_size], output [batch, seq, head, head_size].
// Same half-offset rotation as RotateHalf, but the tables are indexed per head:
//   out[h][r]        = cos[h][r]        * in[h][r]        - sin[h][r]        * in[h][r + half]
//   out[h][r + half] = cos[h][r + half] * in[h][r + half] + sin[h][r + half] * in[h][r]
// Elements at/above rotary_ndims are copied as-is. Computed in FP32.
// ============================================================================
static void rope_qwen_ref(const memory::ptr input, const memory::ptr cos, const memory::ptr sin,
                          memory::ptr output, size_t batch, size_t head_cnt, size_t seq,
                          size_t head_size, size_t rotary_ndims) {
    const size_t half = rotary_ndims / 2;

    cldnn::mem_lock<ov::bfloat16> src_bf16(input, get_test_stream());
    cldnn::mem_lock<ov::float16> src_f16(input, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> cosv_bf16(cos, get_test_stream());
    cldnn::mem_lock<ov::float16> cosv_f16(cos, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> sinv_bf16(sin, get_test_stream());
    cldnn::mem_lock<ov::float16> sinv_f16(sin, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> dst_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> dst_f16(output, get_test_stream());

    auto read_src = [&](size_t i) -> float {
        if (input->get_layout().data_type == data_types::bf16)
            return static_cast<float>(src_bf16[i]);
        else
            return static_cast<float>(src_f16[i]);
    };
    auto read_cos = [&](size_t i) -> float {
        if (cos->get_layout().data_type == data_types::bf16)
            return static_cast<float>(cosv_bf16[i]);
        else
            return static_cast<float>(cosv_f16[i]);
    };
    auto read_sin = [&](size_t i) -> float {
        if (sin->get_layout().data_type == data_types::bf16)
            return static_cast<float>(sinv_bf16[i]);
        else
            return static_cast<float>(sinv_f16[i]);
    };
    auto write_dst = [&](size_t i, float v) {
        if (output->get_layout().data_type == data_types::bf16)
            dst_bf16[i] = ov::bfloat16(v);
        else
            dst_f16[i] = ov::float16(v);
    };

    for (size_t b = 0; b < batch; ++b) {
        for (size_t p = 0; p < seq; ++p) {
            for (size_t h = 0; h < head_cnt; ++h) {
                // input row, table row and output row share the same linear base
                const size_t base = b * seq * head_cnt * head_size + p * head_cnt * head_size + h * head_size;
                for (size_t i = 0; i < half; ++i) {
                    float in1 = read_src(base + i);
                    float in2 = read_src(base + half + i);
                    float c1 = read_cos(base + i);
                    float s1 = read_sin(base + i);
                    float c2 = read_cos(base + half + i);
                    float s2 = read_sin(base + half + i);
                    write_dst(base + i, c1 * in1 - s1 * in2);
                    write_dst(base + half + i, c2 * in2 + s2 * in1);
                }
                for (size_t i = rotary_ndims; i < head_size; ++i) {
                    write_dst(base + i, read_src(base + i));
                }
            }
        }
    }
}

// ============================================================================
// BF16/F16 RoPE reference (ChatGLM mode, config.is_chatglm). Input
// [seq, batch, head_cnt*head_size] bfyx, output [seq, batch, head, head_size].
// Rotate adjacent pairs (r, r+1):
//   cache:     interleaved cos_sin table [seq, batch, 1, rotary_ndims]
//              (cos at even, sin at odd indices)
//   non-cache: per-pair cos/sin tables [seq, batch, 1, rotary_ndims/2]
//   out[r]   = cos * in[r]   - sin * in[r+1]
//   out[r+1] = sin * in[r]   + cos * in[r+1]
// Computed in FP32.
// ============================================================================
static void rope_chatglm_ref(const memory::ptr input, const memory::ptr cos, const memory::ptr sin,
                             memory::ptr output, size_t batch, size_t seq, size_t head_cnt,
                             size_t head_size, size_t rotary_ndims, bool use_rope_cache) {
    const size_t half = rotary_ndims / 2;

    cldnn::mem_lock<ov::bfloat16> src_bf16(input, get_test_stream());
    cldnn::mem_lock<ov::float16> src_f16(input, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> cosv_bf16(cos, get_test_stream());
    cldnn::mem_lock<ov::float16> cosv_f16(cos, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> sinv_bf16(sin, get_test_stream());
    cldnn::mem_lock<ov::float16> sinv_f16(sin, get_test_stream());
    cldnn::mem_lock<ov::bfloat16> dst_bf16(output, get_test_stream());
    cldnn::mem_lock<ov::float16> dst_f16(output, get_test_stream());

    auto read_src = [&](size_t i) -> float {
        if (input->get_layout().data_type == data_types::bf16)
            return static_cast<float>(src_bf16[i]);
        else
            return static_cast<float>(src_f16[i]);
    };
    auto read_cos = [&](size_t i) -> float {
        if (cos->get_layout().data_type == data_types::bf16)
            return static_cast<float>(cosv_bf16[i]);
        else
            return static_cast<float>(cosv_f16[i]);
    };
    auto read_sin = [&](size_t i) -> float {
        if (sin->get_layout().data_type == data_types::bf16)
            return static_cast<float>(sinv_bf16[i]);
        else
            return static_cast<float>(sinv_f16[i]);
    };
    auto write_dst = [&](size_t i, float v) {
        if (output->get_layout().data_type == data_types::bf16)
            dst_bf16[i] = ov::bfloat16(v);
        else
            dst_f16[i] = ov::float16(v);
    };

    for (size_t p = 0; p < seq; ++p) {
        for (size_t b = 0; b < batch; ++b) {
            for (size_t h = 0; h < head_cnt; ++h) {
                // input and output rows share the same linear base
                const size_t base = p * batch * head_cnt * head_size + b * head_cnt * head_size + h * head_size;
                for (size_t rf = 0; rf < half; ++rf) {
                    const size_t r = rf * 2;
                    float in1 = read_src(base + r);
                    float in2 = read_src(base + r + 1);
                    float c, s;
                    if (use_rope_cache) {
                        // interleaved table: cos at even, sin at odd
                        const size_t tb = p * batch * rotary_ndims + b * rotary_ndims;
                        c = read_cos(tb + r);
                        s = read_cos(tb + r + 1);
                    } else {
                        // per-pair tables
                        const size_t tb = p * batch * half + b * half;
                        c = read_cos(tb + rf);
                        s = read_sin(tb + rf);
                    }
                    write_dst(base + r, c * in1 - s * in2);
                    write_dst(base + r + 1, s * in1 + c * in2);
                }
            }
        }
    }
}

enum class rope_variant { rotate_half, interleaved, interleaved_input, interleaved_input_bshd, qwen_per_head, chatglm };

static void run_rope(data_types dt,
                     const ov::PartialShape& in_shape,
                     size_t head_cnt,
                     size_t head_size,
                     bool input_trans0213,
                     bool dynamic,
                     rope_variant variant = rope_variant::rotate_half,
                     bool use_rope_cache = false,
                     bool is_caching_test = false,
                     bool unaligned_input = false) {
    auto& engine = get_test_engine();
    size_t batch = in_shape[0].get_length();
    size_t seq;
    if (variant == rope_variant::chatglm) {
        // chatglm input is [seq, batch, head_cnt*head_size] (seq is the leading dim)
        seq = in_shape[0].get_length();
        batch = in_shape[1].get_length();
    } else if (variant == rope_variant::qwen_per_head || variant == rope_variant::interleaved_input_bshd || input_trans0213) {
        seq = in_shape[1].get_length();
    } else {
        seq = in_shape[2].get_length();
    }
    const size_t rotary_ndims = head_size;  // All tests cover full head_size

    // Variant-specific cos/sin table and output shapes (bfyx)
    ov::PartialShape cos_shape;
    ov::PartialShape out_shape;
    if (variant == rope_variant::chatglm) {
        // non-cache: per-pair cos/sin [seq, batch, 1, rotary_ndims/2]
        // cache: interleaved cos_sin [seq, batch, 1, rotary_ndims]
        cos_shape = ov::PartialShape{static_cast<int64_t>(seq), static_cast<int64_t>(batch), 1,
                                     static_cast<int64_t>(use_rope_cache ? rotary_ndims : rotary_ndims / 2)};
        out_shape = ov::PartialShape{static_cast<int64_t>(seq), static_cast<int64_t>(batch),
                                     static_cast<int64_t>(head_cnt), static_cast<int64_t>(head_size)};
    } else if (variant == rope_variant::qwen_per_head) {
        // input [batch, seq, head_cnt*head_size] -> per-head tables [batch, seq, head, head_size]
        cos_shape = ov::PartialShape{static_cast<int64_t>(batch), static_cast<int64_t>(seq),
                                     static_cast<int64_t>(head_cnt), static_cast<int64_t>(head_size)};
        out_shape = cos_shape;
    } else if (variant == rope_variant::interleaved) {
        // per-element tables with the same layout as the input
        cos_shape = in_shape;
        out_shape = in_shape;
    } else if (variant == rope_variant::interleaved_input_bshd) {
        cos_shape = ov::PartialShape{1, static_cast<int64_t>(seq), 1, static_cast<int64_t>(head_size)};
        out_shape = in_shape;
    } else {
        cos_shape = ov::PartialShape{1, 1, static_cast<int64_t>(seq), static_cast<int64_t>(head_size)};
        // output is [batch, head, seq, head_size] (transpose swaps input dims 1&2)
        out_shape = input_trans0213
            ? ov::PartialShape{static_cast<int64_t>(batch), static_cast<int64_t>(head_cnt),
                               static_cast<int64_t>(seq), static_cast<int64_t>(head_size)}
            : in_shape;
    }

    auto input = engine.allocate_memory({in_shape, dt, format::bfyx});
    auto cos = engine.allocate_memory({cos_shape, dt, format::bfyx});
    auto sin = engine.allocate_memory({cos_shape, dt, format::bfyx});
    auto output_ref = engine.allocate_memory({out_shape, dt, format::bfyx});

    if (dt == data_types::bf16) {
        tests::set_random_values<ov::bfloat16>(input, true, 7, 4);
        tests::set_random_values<ov::bfloat16>(cos, true, 7, 1);
        tests::set_random_values<ov::bfloat16>(sin, true, 7, 1);
    } else if (dt == data_types::f16) {
        tests::set_random_values<ov::float16>(input, true, 10, 4);
        tests::set_random_values<ov::float16>(cos, true, 10, 1);
        tests::set_random_values<ov::float16>(sin, true, 10, 1);
    } else {
        tests::set_random_values<float>(input, true, 10, 4);
        tests::set_random_values<float>(cos, true, 10, 1);
        tests::set_random_values<float>(sin, true, 10, 1);
    }

    if (variant == rope_variant::interleaved) {
        rope_interleaved_ref(input, cos, sin, output_ref, batch, head_cnt, seq, head_size, rotary_ndims);
    } else if (variant == rope_variant::interleaved_input || variant == rope_variant::interleaved_input_bshd) {
        rope_interleaved_input_ref(input, cos, sin, output_ref, batch, head_cnt, seq, head_size, rotary_ndims, variant == rope_variant::interleaved_input_bshd);
    } else if (variant == rope_variant::qwen_per_head) {
        rope_qwen_ref(input, cos, sin, output_ref, batch, head_cnt, seq, head_size, rotary_ndims);
    } else if (variant == rope_variant::chatglm) {
        rope_chatglm_ref(input, cos, sin, output_ref, batch, seq, head_cnt, head_size, rotary_ndims, use_rope_cache);
    } else {
        rope_ref(input, cos, sin, output_ref, batch, head_cnt, seq, head_size, rotary_ndims, input_trans0213);
    }

    ov::op::internal::RoPE::Config config;
    config.head_cnt = head_cnt;
    config.head_size = head_size;
    config.rotary_ndims = rotary_ndims;
    config.input_trans0213 = input_trans0213 && variant == rope_variant::rotate_half;
    config.is_interleaved = variant == rope_variant::interleaved;
    config.input_interleaved = variant == rope_variant::interleaved_input || variant == rope_variant::interleaved_input_bshd;
    config.is_qwen = variant == rope_variant::qwen_per_head;
    config.is_chatglm = variant == rope_variant::chatglm;
    config.use_rope_cache = use_rope_cache;

    topology topology;
    auto in_lay = dynamic
        ? layout{ov::PartialShape{ov::Dimension::dynamic(), ov::Dimension::dynamic(),
                                  ov::Dimension::dynamic(), ov::Dimension::dynamic()},
                 dt, format::bfyx}
        : input->get_layout();
    topology.add(input_layout("input", in_lay));
    const primitive_id rope_input = unaligned_input ? "input_padded" : "input";
    if (unaligned_input) {
        topology.add(reorder(rope_input, input_info("input"), input->get_layout().with_padding(padding({0, 0, 0, 1}, {0, 0, 0, 0}))));
    }
    if (variant == rope_variant::chatglm && use_rope_cache) {
        topology.add(input_layout("cos_sin", cos->get_layout()));
        topology.add(rope("rope", {input_info(rope_input), input_info("cos_sin")}, config));
    } else {
        topology.add(input_layout("cos", cos->get_layout()));
        topology.add(input_layout("sin", sin->get_layout()));
        topology.add(rope("rope", {input_info(rope_input), input_info("cos"), input_info("sin")}, config));
    }

    ExecutionConfig cfg = get_test_default_config(engine);
    if (dynamic)
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto network = get_network(engine, topology, cfg, get_test_stream_ptr(), is_caching_test);
    network->set_input_data("input", input);
    if (variant == rope_variant::chatglm && use_rope_cache) {
        network->set_input_data("cos_sin", cos);
    } else {
        network->set_input_data("cos", cos);
        network->set_input_data("sin", sin);
    }

    auto outputs = network->execute();
    ASSERT_EQ(outputs.size(), size_t(1));
    ASSERT_EQ(outputs.begin()->first, "rope");

    auto output = outputs.at("rope").get_memory();
    ASSERT_EQ(output->get_layout().get_shape(), out_shape.get_shape());

    auto compare = [&](auto&& read_gpu) {
        cldnn::mem_lock<ov::bfloat16> ref_bf16(output_ref, get_test_stream());
        cldnn::mem_lock<ov::float16> ref_f16(output_ref, get_test_stream());
        cldnn::mem_lock<float> ref_f32(output_ref, get_test_stream());
        // BF16 ~7 mantissa bits, F16 ~10; F16 accumulates in half on GPU
        float abs_floor = dt == data_types::f32 ? 1e-5f : 0.02f;
        float rel_tol = dt == data_types::bf16 ? 0.02f : (dt == data_types::f16 ? 0.04f : 1e-5f);
        for (size_t i = 0; i < output_ref->count(); ++i) {
            float gpu_val = read_gpu(i);
            float ref_val = dt == data_types::bf16 ? static_cast<float>(ref_bf16[i]) : dt == data_types::f16 ? static_cast<float>(ref_f16[i]) : ref_f32[i];
            float diff = std::abs(gpu_val - ref_val);
            float tolerance = std::max(abs_floor, std::abs(ref_val) * rel_tol);
            ASSERT_LE(diff, tolerance) << "Mismatch at i=" << i
                << " gpu=" << gpu_val << " ref=" << ref_val << " diff=" << diff;
        }
    };

    if (dt == data_types::bf16) {
        cldnn::mem_lock<ov::bfloat16> out_ptr(output, get_test_stream());
        compare([&](size_t i) { return static_cast<float>(out_ptr[i]); });
    } else if (dt == data_types::f16) {
        cldnn::mem_lock<ov::float16> out_ptr(output, get_test_stream());
        compare([&](size_t i) { return static_cast<float>(out_ptr[i]); });
    } else {
        cldnn::mem_lock<float> out_ptr(output, get_test_stream());
        compare([&](size_t i) {
            return out_ptr[i];
        });
    }
}

class rope_gpu_test : public ::testing::TestWithParam<data_types> {};

static std::string rope_test_name(testing::TestParamInfo<data_types> info) {
    return info.param == data_types::bf16 ? "bf16" : "f16";
}

INSTANTIATE_TEST_SUITE_P(smoke, rope_gpu_test,
                         ::testing::Values(data_types::bf16, data_types::f16),
                         rope_test_name);

// RoPE basic RotateHalf, 2 batches x 2 heads x 4 positions x 8 dims
TEST_P(rope_gpu_test, rope_basic) {
    run_rope(GetParam(), ov::PartialShape{2, 2, 4, 8}, 2, 8, false, false);
}

// RoPE input_trans0213 (input [b, seq, head, HS], output [b, head, seq, HS])
TEST_P(rope_gpu_test, rope_transpose_input) {
    run_rope(GetParam(), ov::PartialShape{2, 4, 2, 8}, 2, 8, true, false);
}

// RoPE larger realistic shape (8 heads, 16 positions, 64 dims) - exercises the F16
// vectorized (VEC_SIZE=16) kernel path
TEST_P(rope_gpu_test, rope_large) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 64}, 8, 64, false, false);
}

// RoPE dynamic shape (seq is dynamic)
TEST_P(rope_gpu_test, rope_dynamic) {
    run_rope(GetParam(), ov::PartialShape{1, 2, 4, 8}, 2, 8, false, true);
}

// RoPE interleaved variant (per-element cos/sin tables), small head - VEC_SIZE=1 path
TEST_P(rope_gpu_test, rope_interleaved) {
    run_rope(GetParam(), ov::PartialShape{2, 2, 4, 8}, 2, 8, false, false, rope_variant::interleaved);
}

// RoPE interleaved variant, 8 heads x 16 positions x 64 dims - VEC_SIZE=16 path
TEST_P(rope_gpu_test, rope_interleaved_large) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 64}, 8, 64, false, false, rope_variant::interleaved);
}

TEST_P(rope_gpu_test, rope_interleaved_input) {
    run_rope(GetParam(), ov::PartialShape{2, 2, 4, 8}, 2, 8, false, false, rope_variant::interleaved_input);
}

TEST_P(rope_gpu_test, rope_interleaved_input_bshd) {
    run_rope(GetParam(), ov::PartialShape{2, 4, 2, 8}, 2, 8, false, false, rope_variant::interleaved_input_bshd);
}

TEST_P(rope_gpu_test, rope_interleaved_input_bshd_dynamic_large) {
    run_rope(GetParam(), ov::PartialShape{1, 16, 8, 128}, 8, 128, false, true, rope_variant::interleaved_input_bshd);
}

TEST_P(rope_gpu_test, rope_interleaved_input_large) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 64}, 8, 64, false, false, rope_variant::interleaved_input);
}

TEST(rope_gpu_f32_test, rope_interleaved_input_vec8) {
    run_rope(data_types::f32, ov::PartialShape{1, 8, 16, 32}, 8, 32, false, false, rope_variant::interleaved_input);
}

TEST_P(rope_gpu_test, rope_interleaved_input_unaligned) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 64}, 8, 64, false, false, rope_variant::interleaved_input, false, false, true);
}

TEST_P(rope_gpu_test, rope_interleaved_input_cached) {
    run_rope(GetParam(), ov::PartialShape{2, 2, 4, 8}, 2, 8, false, false, rope_variant::interleaved_input, false, true);
}

TEST(rope_gpu_test_config, rejects_input_interleaved_with_incompatible_mode) {
    ov::op::internal::RoPE::Config config;
    config.input_interleaved = true;
    config.is_interleaved = true;

    EXPECT_THROW(rope("rope", {input_info("input"), input_info("cos"), input_info("sin")}, config), ov::Exception);
}

// RoPE QWEN per-head variant (input [b, seq, H*HS], per-head cos/sin tables), small head - VEC_SIZE=1 path
TEST_P(rope_gpu_test, rope_qwen) {
    run_rope(GetParam(), ov::PartialShape{2, 4, 16}, 2, 8, false, false, rope_variant::qwen_per_head);
}

// RoPE QWEN per-head variant, 8 heads x 16 positions x 64 dims - VEC_SIZE=16 path
TEST_P(rope_gpu_test, rope_qwen_large) {
    run_rope(GetParam(), ov::PartialShape{1, 16, 512}, 8, 64, false, false, rope_variant::qwen_per_head);
}

// RoPE ChatGLM variant (non-cache per-pair cos/sin, input [seq, batch, H*HS]), small head - VEC_SIZE=1
TEST_P(rope_gpu_test, rope_chatglm) {
    run_rope(GetParam(), ov::PartialShape{4, 2, 16}, 2, 8, false, false, rope_variant::chatglm);
}

// RoPE ChatGLM variant, 8 heads x 64 dims - VEC_SIZE=16 path (UNPACK_BF16_VEC, scalar
// TO_OUTPUT_TYPE write loop, non-cache ushort8 cos/sin read)
TEST_P(rope_gpu_test, rope_chatglm_large) {
    run_rope(GetParam(), ov::PartialShape{16, 1, 512}, 8, 64, false, false, rope_variant::chatglm);
}

// RoPE ChatGLM variant with use_rope_cache (interleaved cos_sin table, 2 inputs), small head - VEC_SIZE=1
TEST_P(rope_gpu_test, rope_chatglm_cache) {
    run_rope(GetParam(), ov::PartialShape{4, 2, 16}, 2, 8, false, false, rope_variant::chatglm, true);
}

// RoPE ChatGLM variant with use_rope_cache, 8 heads x 64 dims - VEC_SIZE=16 path
TEST_P(rope_gpu_test, rope_chatglm_cache_large) {
    run_rope(GetParam(), ov::PartialShape{16, 1, 512}, 8, 64, false, false, rope_variant::chatglm, true);
}

// RoPE with a per-head RMSNorm folded in (FuseRMSRoPE): input 3 is the RMSNorm gamma, and the
// output must match RMSNorm over each head followed by RotateHalf RoPE.
static void run_rope_fused_rms(const ov::PartialShape& in_shape, size_t head_size, bool dynamic) {
    auto& engine = get_test_engine();
    const size_t batch = in_shape[0].get_length(), head_cnt = in_shape[1].get_length(), seq = in_shape[2].get_length();
    const float eps = 1e-6f;
    const ov::PartialShape cos_shape{1, 1, static_cast<int64_t>(seq), static_cast<int64_t>(head_size)};

    auto input = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    auto cos = engine.allocate_memory({cos_shape, data_types::f16, format::bfyx});
    auto sin = engine.allocate_memory({cos_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(head_size)}, data_types::f16, format::bfyx});
    auto normed = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    auto output_ref = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    tests::set_random_values<ov::float16>(input, true, 10, 4);
    tests::set_random_values<ov::float16>(cos, true, 10, 1);
    tests::set_random_values<ov::float16>(sin, true, 10, 1);
    tests::set_random_values<ov::float16>(gamma, true, 10, 2);

    {
        cldnn::mem_lock<ov::float16> in(input, get_test_stream());
        cldnn::mem_lock<ov::float16> g(gamma, get_test_stream());
        cldnn::mem_lock<ov::float16> out(normed, get_test_stream());
        for (size_t row = 0; row < batch * head_cnt * seq; ++row) {
            float ss = 0.0f;
            for (size_t i = 0; i < head_size; ++i)
                ss += static_cast<float>(in[row * head_size + i]) * static_cast<float>(in[row * head_size + i]);
            const float scale = 1.0f / std::sqrt(ss / static_cast<float>(head_size) + eps);
            for (size_t i = 0; i < head_size; ++i)
                out[row * head_size + i] = ov::float16(static_cast<float>(in[row * head_size + i]) * scale * static_cast<float>(g[i]));
        }
    }
    rope_ref(normed, cos, sin, output_ref, batch, head_cnt, seq, head_size, head_size, false);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = head_cnt;
    config.head_size = head_size;
    config.rotary_ndims = head_size;

    const auto in_lay = dynamic ? layout{ov::PartialShape::dynamic(4), data_types::f16, format::bfyx} : input->get_layout();
    topology topology(input_layout("input", in_lay),
                      input_layout("cos", cos->get_layout()),
                      input_layout("sin", sin->get_layout()),
                      data("gamma", gamma),
                      rope("rope", {input_info("input"), input_info("cos"), input_info("sin"), input_info("gamma")}, config, 0, true, eps));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network network(engine, topology, cfg);
    network.set_input_data("input", input);
    network.set_input_data("cos", cos);
    network.set_input_data("sin", sin);
    auto outputs = network.execute();

    cldnn::mem_lock<ov::float16> out(outputs.at("rope").get_memory(), get_test_stream());
    cldnn::mem_lock<ov::float16> ref(output_ref, get_test_stream());
    ASSERT_EQ(out.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = static_cast<float>(ref[i]);
        ASSERT_LE(std::abs(static_cast<float>(out[i]) - r), std::max(0.02f, std::abs(r) * 0.04f)) << "Mismatch at i=" << i;
    }
}

// 16-wide f16 path the fusion is restricted to (head_size % 32 == 0)
TEST(rope_gpu_fused_rms, head64) {
    run_rope_fused_rms(ov::PartialShape{1, 8, 16, 64}, 64, false);
}

TEST(rope_gpu_fused_rms, head128) {
    run_rope_fused_rms(ov::PartialShape{2, 4, 5, 128}, 128, false);
}

TEST(rope_gpu_fused_rms, head128_dynamic) {
    run_rope_fused_rms(ov::PartialShape{1, 16, 7, 128}, 128, true);
}

static void run_partial_rope(data_types dt,
                             const ov::PartialShape& in_shape,
                             size_t head_cnt,
                             size_t head_size,
                             size_t rotary_ndims,
                             bool input_trans0213,
                             bool dynamic,
                             bool infer_head_size_from_layout = false) {
    auto& engine = get_test_engine();
    const size_t batch = in_shape[0].get_length();
    const size_t seq = input_trans0213 ? in_shape[1].get_length() : in_shape[2].get_length();
    const ov::PartialShape cos_shape{1, 1, static_cast<int64_t>(seq), static_cast<int64_t>(rotary_ndims)};
    const ov::PartialShape out_shape = input_trans0213
        ? ov::PartialShape{static_cast<int64_t>(batch), static_cast<int64_t>(head_cnt),
                           static_cast<int64_t>(seq), static_cast<int64_t>(head_size)}
        : in_shape;

    auto input = engine.allocate_memory({in_shape, dt, format::bfyx});
    auto cos = engine.allocate_memory({cos_shape, dt, format::bfyx});
    auto sin = engine.allocate_memory({cos_shape, dt, format::bfyx});
    auto output_ref = engine.allocate_memory({out_shape, dt, format::bfyx});

    if (dt == data_types::bf16) {
        tests::set_random_values<ov::bfloat16>(input, true, 7, 4);
        tests::set_random_values<ov::bfloat16>(cos, true, 7, 1);
        tests::set_random_values<ov::bfloat16>(sin, true, 7, 1);
    } else if (dt == data_types::f16) {
        tests::set_random_values<ov::float16>(input, true, 10, 4);
        tests::set_random_values<ov::float16>(cos, true, 10, 1);
        tests::set_random_values<ov::float16>(sin, true, 10, 1);
    } else {
        tests::set_random_values<float>(input, true, 10, 4);
        tests::set_random_values<float>(cos, true, 10, 1);
        tests::set_random_values<float>(sin, true, 10, 1);
    }

    rope_ref(input, cos, sin, output_ref, batch, head_cnt, seq, head_size, rotary_ndims, input_trans0213);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = head_cnt;
    config.head_size = infer_head_size_from_layout ? 0 : head_size;
    config.rotary_ndims = rotary_ndims;
    config.input_trans0213 = input_trans0213;

    const auto in_lay = dynamic
        ? layout{ov::PartialShape{ov::Dimension::dynamic(),
                                  ov::Dimension::dynamic(),
                                  ov::Dimension::dynamic(),
                                  infer_head_size_from_layout ? ov::Dimension(static_cast<int64_t>(head_size))
                                                              : ov::Dimension::dynamic()},
                 dt,
                 format::bfyx}
        : input->get_layout();
    const auto cos_lay = dynamic
        ? layout{ov::PartialShape{1, 1, ov::Dimension::dynamic(), static_cast<int64_t>(rotary_ndims)}, dt, format::bfyx}
        : cos->get_layout();

    topology topology(input_layout("input", in_lay),
                      input_layout("cos", cos_lay),
                      input_layout("sin", cos_lay),
                      rope("rope", {input_info("input"), input_info("cos"), input_info("sin")}, config));

    ExecutionConfig cfg = get_test_default_config(engine);
    if (dynamic) {
        cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    }
    network network(engine, topology, cfg);
    network.set_input_data("input", input);
    network.set_input_data("cos", cos);
    network.set_input_data("sin", sin);
    auto outputs = network.execute();

    auto output = outputs.at("rope").get_memory();
    ASSERT_EQ(output->get_layout().get_shape(), out_shape.get_shape());

    auto compare = [&](auto&& read_gpu) {
        cldnn::mem_lock<ov::bfloat16> ref_bf16(output_ref, get_test_stream());
        cldnn::mem_lock<ov::float16> ref_f16(output_ref, get_test_stream());
        cldnn::mem_lock<float> ref_f32(output_ref, get_test_stream());
        float abs_floor = dt == data_types::f32 ? 1e-5f : 0.02f;
        float rel_tol = dt == data_types::bf16 ? 0.02f : (dt == data_types::f16 ? 0.04f : 1e-5f);
        for (size_t i = 0; i < output_ref->count(); ++i) {
            float gpu_val = read_gpu(i);
            float ref_val = dt == data_types::bf16 ? static_cast<float>(ref_bf16[i])
                                                   : (dt == data_types::f16 ? static_cast<float>(ref_f16[i]) : ref_f32[i]);
            float diff = std::abs(gpu_val - ref_val);
            float tolerance = std::max(abs_floor, std::abs(ref_val) * rel_tol);
            ASSERT_LE(diff, tolerance) << "Mismatch at i=" << i << " gpu=" << gpu_val << " ref=" << ref_val;
        }
    };

    if (dt == data_types::bf16) {
        cldnn::mem_lock<ov::bfloat16> out_ptr(output, get_test_stream());
        compare([&](size_t i) {
            return static_cast<float>(out_ptr[i]);
        });
    } else if (dt == data_types::f16) {
        cldnn::mem_lock<ov::float16> out_ptr(output, get_test_stream());
        compare([&](size_t i) {
            return static_cast<float>(out_ptr[i]);
        });
    } else {
        cldnn::mem_lock<float> out_ptr(output, get_test_stream());
        compare([&](size_t i) {
            return out_ptr[i];
        });
    }
}

// Partial RotateHalf RoPE (Phi-4 config: rotary_ndims=96, head_size=128, VEC_SIZE=16, tail=32 < half_rotary=48)
TEST_P(rope_gpu_test, rope_partial_phi4_dynamic) {
    run_partial_rope(GetParam(), ov::PartialShape{1, 24, 17, 128}, 24, 128, 96, false, true, false);
    run_partial_rope(GetParam(), ov::PartialShape{1, 24, 1, 128}, 24, 128, 96, false, true, true);
}

TEST_P(rope_gpu_test, rope_partial_phi4_transpose_dynamic) {
    run_partial_rope(GetParam(), ov::PartialShape{1, 17, 24, 128}, 24, 128, 96, true, true, false);
}

// Partial RotateHalf RoPE (Qwen3.6 config: rotary_ndims=64, head_size=256, VEC_SIZE=16, tail=192 > half_rotary=32)
TEST_P(rope_gpu_test, rope_partial_qwen36_large_tail_dynamic) {
    run_partial_rope(GetParam(), ov::PartialShape{1, 8, 13, 256}, 8, 256, 64, false, true, false);
    run_partial_rope(GetParam(), ov::PartialShape{1, 1, 8, 256}, 8, 256, 64, true, true, true);
}

// Partial RotateHalf RoPE with unaligned tail remainder (rotary_ndims=96, head_size=104, tail=8 < VEC_SIZE=16)
TEST_P(rope_gpu_test, rope_partial_unaligned_tail_dynamic) {
    run_partial_rope(GetParam(), ov::PartialShape{1, 4, 7, 104}, 4, 104, 96, false, true, false);
}

TEST(rope_gpu_f32_test, rope_partial_vec8_dynamic) {
    run_partial_rope(data_types::f32, ov::PartialShape{1, 9, 4, 128}, 4, 128, 96, true, true, true);
}

namespace {
void run_rope_fused_rms_general(data_types in_dt,
                                data_types cos_dt,
                                size_t batch,
                                size_t head_cnt,
                                size_t seq,
                                size_t head_size,
                                size_t rotary_ndims,
                                bool fuse_rms,
                                bool has_gamma,
                                data_types gamma_dt,
                                bool input_trans0213,
                                bool dynamic) {
    auto& engine = get_test_engine();
    constexpr float eps = 1e-6f;
    const ov::Shape in_shape = input_trans0213
                                   ? ov::Shape{batch, seq, head_cnt, head_size}
                                   : ov::Shape{batch, head_cnt, seq, head_size};
    const ov::Shape out_shape{batch, head_cnt, seq, head_size};
    const ov::Shape cos_shape{1, 1, seq, rotary_ndims};

    auto input_mem = engine.allocate_memory({in_shape, in_dt, format::bfyx});
    auto cos_mem = engine.allocate_memory({cos_shape, cos_dt, format::bfyx});
    auto sin_mem = engine.allocate_memory({cos_shape, cos_dt, format::bfyx});
    memory::ptr gamma_mem = nullptr;
    if (fuse_rms && has_gamma) {
        gamma_mem = engine.allocate_memory({ov::Shape{head_size}, gamma_dt, format::bfyx});
    }

    const size_t total_elems = ov::shape_size(in_shape);
    std::vector<float> in_f32(total_elems);
    std::vector<float> cos_f32(seq * rotary_ndims);
    std::vector<float> sin_f32(seq * rotary_ndims);
    std::vector<float> gamma_f32(head_size, 1.0f);

    if (in_dt == data_types::f16) {
        std::vector<ov::float16> tmp(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            tmp[i] = ov::float16(static_cast<float>(static_cast<int>((i * 11 + 5) % 97) - 48) / 32.0f);
            in_f32[i] = static_cast<float>(tmp[i]);
        }
        set_values(input_mem, tmp);
    } else {
        std::vector<ov::bfloat16> tmp(total_elems);
        for (size_t i = 0; i < total_elems; ++i) {
            tmp[i] = ov::bfloat16(static_cast<float>(static_cast<int>((i * 11 + 5) % 97) - 48) / 32.0f);
            in_f32[i] = static_cast<float>(tmp[i]);
        }
        set_values(input_mem, tmp);
    }

    if (cos_dt == data_types::f32) {
        for (size_t i = 0; i < cos_f32.size(); ++i) {
            const float angle = static_cast<float>(i % 67) * 0.05f;
            cos_f32[i] = std::cos(angle);
            sin_f32[i] = std::sin(angle);
        }
        set_values(cos_mem, cos_f32);
        set_values(sin_mem, sin_f32);
    } else if (cos_dt == data_types::f16) {
        std::vector<ov::float16> tc(cos_f32.size()), ts(sin_f32.size());
        for (size_t i = 0; i < cos_f32.size(); ++i) {
            const float angle = static_cast<float>(i % 67) * 0.05f;
            tc[i] = ov::float16(std::cos(angle));
            ts[i] = ov::float16(std::sin(angle));
            cos_f32[i] = static_cast<float>(tc[i]);
            sin_f32[i] = static_cast<float>(ts[i]);
        }
        set_values(cos_mem, tc);
        set_values(sin_mem, ts);
    } else {
        std::vector<ov::bfloat16> tc(cos_f32.size()), ts(sin_f32.size());
        for (size_t i = 0; i < cos_f32.size(); ++i) {
            const float angle = static_cast<float>(i % 67) * 0.05f;
            tc[i] = ov::bfloat16(std::cos(angle));
            ts[i] = ov::bfloat16(std::sin(angle));
            cos_f32[i] = static_cast<float>(tc[i]);
            sin_f32[i] = static_cast<float>(ts[i]);
        }
        set_values(cos_mem, tc);
        set_values(sin_mem, ts);
    }

    if (fuse_rms && has_gamma) {
        if (gamma_dt == data_types::f32) {
            for (size_t i = 0; i < head_size; ++i) {
                gamma_f32[i] = 0.75f + static_cast<float>(i % 19) / 32.0f;
            }
            set_values(gamma_mem, gamma_f32);
        } else if (gamma_dt == data_types::f16) {
            std::vector<ov::float16> tg(head_size);
            for (size_t i = 0; i < head_size; ++i) {
                tg[i] = ov::float16(0.75f + static_cast<float>(i % 19) / 32.0f);
                gamma_f32[i] = static_cast<float>(tg[i]);
            }
            set_values(gamma_mem, tg);
        } else {
            std::vector<ov::bfloat16> tg(head_size);
            for (size_t i = 0; i < head_size; ++i) {
                tg[i] = ov::bfloat16(0.75f + static_cast<float>(i % 19) / 32.0f);
                gamma_f32[i] = static_cast<float>(tg[i]);
            }
            set_values(gamma_mem, tg);
        }
    }

    std::vector<float> ref_out(total_elems, 0.0f);
    const size_t half = rotary_ndims / 2;
    for (size_t b = 0; b < batch; ++b) {
        for (size_t h = 0; h < head_cnt; ++h) {
            for (size_t p = 0; p < seq; ++p) {
                const size_t in_base = input_trans0213
                                           ? (((b * seq + p) * head_cnt + h) * head_size)
                                           : (((b * head_cnt + h) * seq + p) * head_size);
                const size_t out_base = ((b * head_cnt + h) * seq + p) * head_size;
                std::vector<float> normed_row(head_size);
                if (fuse_rms) {
                    float ss = 0.0f;
                    for (size_t d = 0; d < head_size; ++d) {
                        ss += in_f32[in_base + d] * in_f32[in_base + d];
                    }
                    const float scale = 1.0f / std::sqrt(ss / static_cast<float>(head_size) + eps);
                    for (size_t d = 0; d < head_size; ++d) {
                        normed_row[d] = in_f32[in_base + d] * scale * gamma_f32[d];
                    }
                } else {
                    for (size_t d = 0; d < head_size; ++d) {
                        normed_row[d] = in_f32[in_base + d];
                    }
                }
                const size_t cs_base = p * rotary_ndims;
                for (size_t r = 0; r < half; ++r) {
                    const float x1 = normed_row[r];
                    const float x2 = normed_row[half + r];
                    ref_out[out_base + r] = cos_f32[cs_base + r] * x1 - sin_f32[cs_base + r] * x2;
                    ref_out[out_base + half + r] = cos_f32[cs_base + half + r] * x2 + sin_f32[cs_base + half + r] * x1;
                }
                for (size_t d = rotary_ndims; d < head_size; ++d) {
                    ref_out[out_base + d] = normed_row[d];
                }
            }
        }
    }

    ov::op::internal::RoPE::Config config;
    config.head_cnt = head_cnt;
    config.head_size = head_size;
    config.rotary_ndims = rotary_ndims;
    config.input_trans0213 = input_trans0213;

    const auto in_lay = dynamic
                            ? layout{ov::PartialShape{-1, -1, -1, static_cast<int64_t>(head_size)}, in_dt, format::bfyx}
                            : input_mem->get_layout();
    const auto cos_lay = dynamic
                             ? layout{ov::PartialShape{1, 1, -1, static_cast<int64_t>(rotary_ndims)}, cos_dt, format::bfyx}
                             : cos_mem->get_layout();

    topology topo;
    topo.add(input_layout("input", in_lay));
    topo.add(input_layout("cos", cos_lay));
    topo.add(input_layout("sin", cos_lay));
    std::vector<input_info> rope_ins = {input_info("input"), input_info("cos"), input_info("sin")};
    if (fuse_rms && has_gamma) {
        topo.add(data("gamma", gamma_mem));
        rope_ins.push_back(input_info("gamma"));
    }
    topo.add(rope("rope", rope_ins, config, 0, fuse_rms, fuse_rms ? eps : 0.0f, fuse_rms && has_gamma));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    network net(engine, topo, cfg);
    net.set_input_data("input", input_mem);
    net.set_input_data("cos", cos_mem);
    net.set_input_data("sin", sin_mem);
    auto out_mem = net.execute().at("rope").get_memory();
    ASSERT_EQ(out_mem->get_layout().get_shape(), out_shape);

    const float abs_tol = in_dt == data_types::bf16 ? 0.04f : 0.02f;
    const float rel_tol = in_dt == data_types::bf16 ? 0.05f : 0.04f;
    if (in_dt == data_types::f16) {
        cldnn::mem_lock<ov::float16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (size_t i = 0; i < total_elems; ++i) {
            const float r = ref_out[i];
            ASSERT_LE(std::fabs(static_cast<float>(out_ptr[i]) - r), std::max(abs_tol, std::fabs(r) * rel_tol))
                << "Mismatch at i=" << i;
        }
    } else {
        cldnn::mem_lock<ov::bfloat16, mem_lock_type::read> out_ptr(out_mem, get_test_stream());
        for (size_t i = 0; i < total_elems; ++i) {
            const float r = ref_out[i];
            ASSERT_LE(std::fabs(static_cast<float>(out_ptr[i]) - r), std::max(abs_tol, std::fabs(r) * rel_tol))
                << "Mismatch at i=" << i;
        }
    }
}
}  // namespace

TEST(rope_gpu_fused_rms, partial_rope_d256_ndims64_and_128_butterfly) {
    run_rope_fused_rms_general(data_types::f16, data_types::f16, 1, 8, 13, 256, 64, true, true, data_types::f16, false, true);
    run_rope_fused_rms_general(data_types::f16, data_types::f16, 1, 2, 1, 256, 64, true, true, data_types::f16, true, true);
    run_rope_fused_rms_general(data_types::f16, data_types::f16, 1, 8, 5, 256, 128, true, true, data_types::f16, false, false);
}

TEST(rope_gpu_fused_rms, fp32_cos_sin_vectorized_and_fused_rms) {
    run_rope_fused_rms_general(data_types::f16, data_types::f32, 1, 8, 9, 128, 128, false, false, data_types::f16, false, true);
    run_rope_fused_rms_general(data_types::bf16, data_types::f32, 1, 8, 9, 128, 128, false, false, data_types::bf16, true, true);
    run_rope_fused_rms_general(data_types::f16, data_types::f32, 1, 8, 7, 256, 256, true, true, data_types::f32, false, true);
    run_rope_fused_rms_general(data_types::f16, data_types::f32, 1, 4, 1, 256, 64, true, true, data_types::f16, true, true);
    run_rope_fused_rms_general(data_types::bf16, data_types::f32, 1, 4, 3, 256, 64, true, true, data_types::bf16, false, true);
}

TEST(rope_gpu_fused_rms, non_affine_without_gamma_d256_and_d512) {
    run_rope_fused_rms_general(data_types::f16, data_types::f16, 1, 8, 5, 256, 256, true, false, data_types::f16, true, true);
    run_rope_fused_rms_general(data_types::f16, data_types::f32, 1, 1, 3, 512, 512, true, false, data_types::f16, false, true);
    run_rope_fused_rms_general(data_types::f16, data_types::f16, 1, 4, 1, 256, 64, true, false, data_types::f16, false, true);
}
