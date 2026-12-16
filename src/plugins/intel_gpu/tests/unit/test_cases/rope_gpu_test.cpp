// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <intel_gpu/primitives/data.hpp>
#include <intel_gpu/primitives/input_layout.hpp>
#include <intel_gpu/primitives/reorder.hpp>
#include <intel_gpu/primitives/rope.hpp>

#include <openvino/op/concat.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/reshape.hpp>
#include <openvino/op/transpose.hpp>
#include <openvino/op/unsqueeze.hpp>
#include <openvino/op/variadic_split.hpp>
#include <openvino/op/add.hpp>
#include <openvino/op/multiply.hpp>
#include <openvino/core/any.hpp>
#include <openvino/runtime/compiled_model.hpp>
#include <openvino/runtime/core.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <openvino/runtime/tensor.hpp>
#include <ov_ops/rms.hpp>
#include <sstream>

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

    auto out_off = [&](size_t b, size_t h, size_t p, size_t x) {
        return b * head_cnt * seq * head_size + h * seq * head_size + p * head_size + x;
    };
    // Cos/Sin tables only cover the rotary part of the head.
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
                // Channels [rotary_ndims, head_size) are not rotated and must be passed through.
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
                for (size_t i = rotary_ndims; i < head_size; ++i) {
                    const float tail = read(src_bf16, src_f16, src_f32, data_type, base + i);
                    if (data_type == data_types::bf16) {
                        dst_bf16[base + i] = ov::bfloat16(tail);
                    } else if (data_type == data_types::f16) {
                        dst_f16[base + i] = ov::float16(tail);
                    } else {
                        dst_f32[base + i] = tail;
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
                     bool unaligned_input = false,
                     size_t partial_rotary_ndims = 0) {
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
    // Full head_size is rotated unless a partial rotary size is requested.
    const size_t rotary_ndims = partial_rotary_ndims ? partial_rotary_ndims : head_size;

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
        // rotate-half tables cover the rotary part only, the interleaved-input tables span the whole head
        cos_shape = ov::PartialShape{1, 1, static_cast<int64_t>(seq),
                                     static_cast<int64_t>(variant == rope_variant::rotate_half ? rotary_ndims : head_size)};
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

// Partial RoPE (rotary_ndims < head_size): the unrotated tail channels must be copied to the output.
// 64 of 128 channels - the case produced by RoPEFusionIOSlicing, VEC_SIZE=16 (f16/bf16)
TEST_P(rope_gpu_test, rope_partial_half) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 128}, 8, 128, false, false, rope_variant::rotate_half, false, false, false, 64);
}

TEST_P(rope_gpu_test, rope_partial_half_transpose_input) {
    run_rope(GetParam(), ov::PartialShape{1, 16, 8, 128}, 8, 128, true, false, rope_variant::rotate_half, false, false, false, 64);
}

TEST_P(rope_gpu_test, rope_partial_half_dynamic) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 128}, 8, 128, false, true, rope_variant::rotate_half, false, false, false, 64);
}

// Tail longer than one chunk per work item (rotary 32, tail 96) and tail shorter than a chunk (rotary 32, tail 8)
TEST_P(rope_gpu_test, rope_partial_half_long_tail) {
    run_rope(GetParam(), ov::PartialShape{1, 4, 8, 128}, 4, 128, false, false, rope_variant::rotate_half, false, false, false, 32);
}

TEST_P(rope_gpu_test, rope_partial_half_short_tail) {
    run_rope(GetParam(), ov::PartialShape{1, 4, 8, 40}, 4, 40, false, false, rope_variant::rotate_half, false, false, false, 32);
}

// Small rotary size selects the scalar (VEC_SIZE=1, reversed GWS) kernel
TEST_P(rope_gpu_test, rope_partial_half_scalar) {
    run_rope(GetParam(), ov::PartialShape{2, 2, 4, 24}, 2, 24, false, false, rope_variant::rotate_half, false, false, false, 8);
}

TEST(rope_gpu_f32_test, rope_partial_interleaved_input_vec8) {
    run_rope(data_types::f32, ov::PartialShape{1, 8, 16, 64}, 8, 64, false, false, rope_variant::interleaved_input, false, false, false, 32);
}

TEST_P(rope_gpu_test, rope_partial_interleaved) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 128}, 8, 128, false, false, rope_variant::interleaved, false, false, false, 64);
}

TEST_P(rope_gpu_test, rope_partial_interleaved_scalar) {
    run_rope(GetParam(), ov::PartialShape{2, 2, 4, 24}, 2, 24, false, false, rope_variant::interleaved, false, false, false, 8);
}

TEST_P(rope_gpu_test, rope_partial_interleaved_input) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 16, 128}, 8, 128, false, false, rope_variant::interleaved_input, false, false, false, 64);
}

TEST_P(rope_gpu_test, rope_partial_interleaved_input_bshd) {
    run_rope(GetParam(), ov::PartialShape{1, 16, 8, 128}, 8, 128, false, false, rope_variant::interleaved_input_bshd, false, false, false, 64);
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
// Partial Qwen RoPE (rotary_ndims < head_size): the tail is copied, also when it is longer than the rotated half
TEST_P(rope_gpu_test, rope_qwen_partial) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 4 * 128}, 4, 128, false, false, rope_variant::qwen_per_head, false, false, false, 64);
}

TEST_P(rope_gpu_test, rope_qwen_partial_long_tail) {
    run_rope(GetParam(), ov::PartialShape{1, 8, 4 * 128}, 4, 128, false, false, rope_variant::qwen_per_head, false, false, false, 32);
}

TEST_P(rope_gpu_test, rope_qwen_partial_scalar) {
    run_rope(GetParam(), ov::PartialShape{2, 4, 2 * 24}, 2, 24, false, false, rope_variant::qwen_per_head, false, false, false, 8);
}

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
// output must match RMSNorm over the full head followed by RotateHalf RoPE over rotary_ndims
// (with normalized unrotated tail [rotary_ndims, head_size) when rotary_ndims < head_size).
static void run_rope_fused_rms(const ov::PartialShape& in_shape,
                               size_t head_size,
                               bool dynamic,
                               size_t rotary_ndims = 0,
                               bool input_trans0213 = false,
                               bool is_caching_test = false,
                               bool dynamic_static_head = false,
                               bool config_head_equals_rotary = false) {
    if (rotary_ndims == 0) {
        rotary_ndims = head_size;
    }
    auto& engine = get_test_engine();
    const size_t batch = in_shape[0].get_length();
    const size_t head_cnt = input_trans0213 ? in_shape[2].get_length() : in_shape[1].get_length();
    const size_t seq = input_trans0213 ? in_shape[1].get_length() : in_shape[2].get_length();
    const float eps = 1e-6f;
    const ov::PartialShape out_shape{static_cast<int64_t>(batch),
                                     static_cast<int64_t>(head_cnt),
                                     static_cast<int64_t>(seq),
                                     static_cast<int64_t>(head_size)};
    const ov::PartialShape cos_shape{1, 1, static_cast<int64_t>(seq), static_cast<int64_t>(rotary_ndims)};

    auto input = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    auto cos = engine.allocate_memory({cos_shape, data_types::f16, format::bfyx});
    auto sin = engine.allocate_memory({cos_shape, data_types::f16, format::bfyx});
    auto gamma = engine.allocate_memory({ov::PartialShape{static_cast<int64_t>(head_size)}, data_types::f16, format::bfyx});
    auto normed = engine.allocate_memory({in_shape, data_types::f16, format::bfyx});
    auto output_ref = engine.allocate_memory({out_shape, data_types::f16, format::bfyx});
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
    rope_ref(normed, cos, sin, output_ref, batch, head_cnt, seq, head_size, rotary_ndims, input_trans0213);

    ov::op::internal::RoPE::Config config;
    config.head_cnt = head_cnt;
    config.head_size = config_head_equals_rotary ? rotary_ndims : head_size;
    config.rotary_ndims = rotary_ndims;
    config.input_trans0213 = input_trans0213;

    const auto dyn_shape = dynamic_static_head
                               ? ov::PartialShape{-1, -1, -1, static_cast<int64_t>(head_size)}
                               : ov::PartialShape::dynamic(4);
    const auto in_lay = dynamic ? layout{dyn_shape, data_types::f16, format::bfyx} : input->get_layout();
    const auto cs_lay = dynamic ? layout{ov::PartialShape{1, 1, -1, static_cast<int64_t>(rotary_ndims)}, data_types::f16, format::bfyx}
                                : cos->get_layout();
    topology topology(input_layout("input", in_lay),
                      input_layout("cos", cs_lay),
                      input_layout("sin", cs_lay),
                      data("gamma", gamma),
                      rope("rope", {input_info("input"), input_info("cos"), input_info("sin"), input_info("gamma")}, config, 0, true, eps));

    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));
    auto network = get_network(engine, topology, cfg, get_test_stream_ptr(), is_caching_test);
    network->set_input_data("input", input);
    network->set_input_data("cos", cos);
    network->set_input_data("sin", sin);
    auto outputs = network->execute();

    cldnn::mem_lock<ov::float16> out(outputs.at("rope").get_memory(), get_test_stream());
    cldnn::mem_lock<ov::float16> ref(output_ref, get_test_stream());
    ASSERT_EQ(out.size(), ref.size());
    for (size_t i = 0; i < ref.size(); ++i) {
        const float r = static_cast<float>(ref[i]);
        ASSERT_LE(std::abs(static_cast<float>(out[i]) - r), std::max(0.02f, std::abs(r) * 0.04f)) << "Mismatch at i=" << i;
    }
}

// 16-wide f16 path the fusion is restricted to (rotary_ndims % 32 == 0)
TEST(rope_gpu_fused_rms, head64) {
    run_rope_fused_rms(ov::PartialShape{1, 8, 16, 64}, 64, false);
}

TEST(rope_gpu_fused_rms, head128) {
    run_rope_fused_rms(ov::PartialShape{2, 4, 5, 128}, 128, false);
}

TEST(rope_gpu_fused_rms, head128_dynamic) {
    run_rope_fused_rms(ov::PartialShape{1, 16, 7, 128}, 128, true);
}

// 12 rows of 4 work items along gws[2]: 4 heads share a 16-lane sub-group (head128 and head128_dynamic pack
// along gws[1] instead: 5 and 7 rows give no divisor that fits)
TEST(rope_gpu_fused_rms, head128_packed) {
    run_rope_fused_rms(ov::PartialShape{1, 2, 12, 128}, 128, false);
}

TEST(rope_gpu_fused_rms, head256_packed_dynamic) {
    run_rope_fused_rms(ov::PartialShape{1, 2, 6, 256}, 256, true);
}

// 32 work items per head: one head per workgroup with the local-memory reduction
TEST(rope_gpu_fused_rms, head1024_local_memory) {
    run_rope_fused_rms(ov::PartialShape{1, 2, 3, 1024}, 1024, false);
}

// Partial RoPE + fused RMSNorm: normalize over full head_size, rotate [0, rotary_ndims), normalize tail [rotary_ndims, head_size)
TEST(rope_gpu_fused_rms, partial_head256_rotary64_decode) {
    run_rope_fused_rms(ov::PartialShape{1, 16, 1, 256}, 256, false, 64);
}

TEST(rope_gpu_fused_rms, partial_head256_rotary64_decode_dynamic) {
    run_rope_fused_rms(ov::PartialShape{1, 16, 1, 256}, 256, true, 64, false, false, true, true);
}

TEST(rope_gpu_fused_rms, partial_head256_rotary64_prefill_packed) {
    run_rope_fused_rms(ov::PartialShape{1, 4, 12, 256}, 256, false, 64);
}

TEST(rope_gpu_fused_rms, partial_head256_rotary64_prefill_dynamic) {
    run_rope_fused_rms(ov::PartialShape{2, 4, 7, 256}, 256, true, 64, false, false, false, true);
}

TEST(rope_gpu_fused_rms, partial_head256_rotary64_trans0213) {
    run_rope_fused_rms(ov::PartialShape{1, 5, 8, 256}, 256, false, 64, true);
}

TEST(rope_gpu_fused_rms, partial_head256_rotary64_cached) {
    run_rope_fused_rms(ov::PartialShape{1, 8, 5, 256}, 256, false, 64, false, true);
}

TEST(rope_gpu_fused_rms, partial_head128_rotary64) {
    run_rope_fused_rms(ov::PartialShape{1, 8, 7, 128}, 128, false, 64);
}

TEST(rope_gpu_fused_rms, partial_head128_rotary64_dynamic) {
    run_rope_fused_rms(ov::PartialShape{1, 8, 7, 128}, 128, true, 64);
}

// Single worker per head (RMS_WORKERS=1), wide tail (96 = 6 * VEC_SIZE)
TEST(rope_gpu_fused_rms, partial_head128_rotary32_decode) {
    run_rope_fused_rms(ov::PartialShape{1, 16, 1, 128}, 128, false, 32);
}

TEST(rope_gpu_fused_rms, partial_head128_rotary32_prefill) {
    run_rope_fused_rms(ov::PartialShape{1, 4, 8, 128}, 128, false, 32);
}

// Exact single-vector tail (16 elements)
TEST(rope_gpu_fused_rms, partial_head80_rotary64) {
    run_rope_fused_rms(ov::PartialShape{1, 4, 5, 80}, 80, false, 64);
}

// Non-vector-aligned tails: short tail (< VEC_SIZE) and vector + trailing scalar remainder
TEST(rope_gpu_fused_rms, partial_head72_rotary64_short_tail) {
    run_rope_fused_rms(ov::PartialShape{1, 4, 5, 72}, 72, false, 64);
}

TEST(rope_gpu_fused_rms, partial_head88_rotary64_vec_plus_scalar_tail) {
    run_rope_fused_rms(ov::PartialShape{1, 4, 5, 88}, 88, false, 64);
}

// Local-memory reduction path (RMS_WORKERS > 16) with partial RoPE tail
TEST(rope_gpu_fused_rms, partial_head1280_rotary1024_local_memory) {
    run_rope_fused_rms(ov::PartialShape{1, 2, 3, 1280}, 1280, false, 1024);
}

TEST(rope_gpu_fused_rms, partial_head640_rotary576_local_memory_dynamic) {
    run_rope_fused_rms(ov::PartialShape{1, 2, 4, 640}, 640, true, 576);
}

// A partial rotate-half RoPE as exported: VariadicSplit -> rotate-half over the first `rotary` channels -> Concat with the
// untouched tail. The GPU pipeline fuses it into one RoPE (RoPEFusionIOSlicing) whose kernel must pass the tail through.
static void run_partial_rope_model(ov::element::Type precision, size_t head_size, size_t rotary) {
    const size_t batch = 1, heads = 4, seq = 7, half = rotary / 2;
    auto i64 = [](std::vector<int64_t> v) {
        return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{v.size()}, v);
    };
    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{batch, heads, seq, head_size});
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{batch, seq, rotary});
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, ov::Shape{batch, seq, rotary});
    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {3});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(x, axis, i64({static_cast<int64_t>(rotary), static_cast<int64_t>(head_size - rotary)}));
    auto halves = std::make_shared<ov::op::v1::VariadicSplit>(split->output(0), axis, i64({static_cast<int64_t>(half), static_cast<int64_t>(half)}));
    auto minus_one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.0f});
    auto rotated = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{std::make_shared<ov::op::v1::Multiply>(halves->output(1), minus_one), halves->output(0)}, -1);
    auto rows = [&](const ov::Output<ov::Node>& t) {
        return std::make_shared<ov::op::v0::Unsqueeze>(t, i64({1}));
    };
    auto rope = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(split->output(0), rows(cos)),
                                                  std::make_shared<ov::op::v1::Multiply>(rotated, rows(sin)));
    auto result = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{rope, split->output(1)}, -1);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{x, cos, sin});

    ov::Core core;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(precision));
    size_t rope_nodes = 0, split_concat_nodes = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ops()) {
        const auto it = op->get_rt_info().find("layerType");
        const auto type = it != op->get_rt_info().end() ? it->second.as<std::string>() : std::string("?");
        rope_nodes += (type == "RoPE" || type == "rope");
        split_concat_nodes += (type == "Concat" || type == "concat" || type == "VariadicSplit" || type == "Split" || type == "split" ||
                               type == "StridedSlice" || type == "Slice" || type == "crop");
    }
    EXPECT_EQ(rope_nodes, 1u);
    EXPECT_EQ(split_concat_nodes, 0u) << "the partial RoPE kept its slice / concat";

    std::vector<float> xv(batch * heads * seq * head_size), cv(batch * seq * rotary), sv(batch * seq * rotary);
    std::mt19937 gen(42);
    std::uniform_real_distribution<float> dist(-4.f, 4.f);
    for (auto& v : xv) v = dist(gen);
    for (auto& v : cv) v = dist(gen) / 4.f;
    for (auto& v : sv) v = dist(gen) / 4.f;
    auto req = compiled.create_infer_request();
    auto set = [&](size_t idx, const std::vector<float>& v) {
        auto t = req.get_input_tensor(idx);
        std::copy(v.begin(), v.end(), t.data<float>());
    };
    set(0, xv);
    set(1, cv);
    set(2, sv);
    req.infer();
    auto out = req.get_output_tensor(0);
    ASSERT_EQ(out.get_size(), xv.size());
    const float* got = out.data<float>();
    const float tol = precision == ov::element::f16 ? 2e-2f : 1e-5f;
    for (size_t b = 0; b < batch; ++b)
        for (size_t h = 0; h < heads; ++h)
            for (size_t p = 0; p < seq; ++p) {
                const size_t base = ((b * heads + h) * seq + p) * head_size;
                const size_t cs = (b * seq + p) * rotary;
                for (size_t i = 0; i < head_size; ++i) {
                    float expected;
                    if (i < half) {
                        expected = cv[cs + i] * xv[base + i] - sv[cs + i] * xv[base + i + half];
                    } else if (i < rotary) {
                        expected = cv[cs + i] * xv[base + i] + sv[cs + i] * xv[base + i - half];
                    } else {
                        expected = xv[base + i];
                    }
                    const float diff = std::abs(got[base + i] - expected);
                    ASSERT_LE(diff, std::max(tol, std::abs(expected) * tol)) << "b=" << b << " h=" << h << " p=" << p << " i=" << i
                                                                             << " got=" << got[base + i] << " expected=" << expected;
                }
            }
}

TEST(rope_gpu_partial_model, f32_head128_rotary64) {
    run_partial_rope_model(ov::element::f32, 128, 64);
}

TEST(rope_gpu_partial_model, f16_head128_rotary64) {
    run_partial_rope_model(ov::element::f16, 128, 64);
}

// End-to-end GPU pipeline test: RMS(full head_size) -> [optional Transpose(0,2,1,3)] -> partial RotateHalf RoPE.
// Verifies RoPEFusionIOSlicing + FuseRMSRoPE collapse everything into a single 4-input RoPE kernel and that both
// the rotated channels and the normalized unrotated tail match standalone RMSNorm -> partial RoPE.
static void run_partial_rms_rope_model(size_t head_size,
                                       size_t rotary,
                                       size_t seq,
                                       bool dynamic_seq,
                                       bool with_transpose,
                                       bool test_cache_roundtrip) {
    const size_t batch = 1, heads = 4, half = rotary / 2;
    const float eps = 1e-6f;
    auto i64 = [](std::vector<int64_t> v) {
        return ov::op::v0::Constant::create(ov::element::i64, ov::Shape{v.size()}, v);
    };

    const ov::Dimension seq_dim = dynamic_seq ? ov::Dimension::dynamic() : ov::Dimension(static_cast<int64_t>(seq));
    const ov::PartialShape x_shape =
        with_transpose ? ov::PartialShape{static_cast<int64_t>(batch), seq_dim, static_cast<int64_t>(heads), static_cast<int64_t>(head_size)}
                       : ov::PartialShape{static_cast<int64_t>(batch), static_cast<int64_t>(heads), seq_dim, static_cast<int64_t>(head_size)};
    const ov::PartialShape cs_shape{static_cast<int64_t>(batch), seq_dim, static_cast<int64_t>(rotary)};

    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dist(-3.f, 3.f);
    std::vector<float> gv(head_size);
    for (auto& v : gv) v = 0.5f + std::abs(dist(gen)) * 0.5f;

    auto x = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, x_shape);
    auto cos = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, cs_shape);
    auto sin = std::make_shared<ov::op::v0::Parameter>(ov::element::f32, cs_shape);
    auto gamma = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{head_size}, gv);

    ov::Output<ov::Node> normed = std::make_shared<ov::op::internal::RMS>(x, gamma, eps);
    if (with_transpose) {
        normed = std::make_shared<ov::op::v1::Transpose>(normed, i64({0, 2, 1, 3}));
    }

    auto axis = ov::op::v0::Constant::create(ov::element::i64, ov::Shape{}, {3});
    auto split = std::make_shared<ov::op::v1::VariadicSplit>(normed, axis, i64({static_cast<int64_t>(rotary), static_cast<int64_t>(head_size - rotary)}));
    auto halves = std::make_shared<ov::op::v1::VariadicSplit>(split->output(0), axis, i64({static_cast<int64_t>(half), static_cast<int64_t>(half)}));
    auto minus_one = ov::op::v0::Constant::create(ov::element::f32, ov::Shape{}, {-1.0f});
    auto rotated = std::make_shared<ov::op::v0::Concat>(
        ov::OutputVector{std::make_shared<ov::op::v1::Multiply>(halves->output(1), minus_one), halves->output(0)}, -1);
    auto rows = [&](const ov::Output<ov::Node>& t) {
        return std::make_shared<ov::op::v0::Unsqueeze>(t, i64({1}));
    };
    auto rope = std::make_shared<ov::op::v1::Add>(std::make_shared<ov::op::v1::Multiply>(split->output(0), rows(cos)),
                                                  std::make_shared<ov::op::v1::Multiply>(rotated, rows(sin)));
    auto result = std::make_shared<ov::op::v0::Concat>(ov::OutputVector{rope, split->output(1)}, -1);
    auto model = std::make_shared<ov::Model>(ov::OutputVector{result}, ov::ParameterVector{x, cos, sin});

    ov::Core core;
    auto compiled = core.compile_model(model, "GPU", ov::hint::inference_precision(ov::element::f16));

    size_t rope_nodes = 0, rms_nodes = 0, split_concat_nodes = 0;
    for (const auto& op : compiled.get_runtime_model()->get_ops()) {
        const auto it = op->get_rt_info().find("layerType");
        const auto type = it != op->get_rt_info().end() ? it->second.as<std::string>() : std::string("?");
        rope_nodes += (type == "RoPE" || type == "rope");
        rms_nodes += (type == "RMS" || type == "rms");
        split_concat_nodes += (type == "Concat" || type == "concat" || type == "VariadicSplit" || type == "Split" || type == "split" ||
                               type == "StridedSlice" || type == "Slice" || type == "crop");
    }
    EXPECT_EQ(rope_nodes, 1u);
    EXPECT_EQ(rms_nodes, 0u) << "RMSNorm was not fused into partial RoPE";
    EXPECT_EQ(split_concat_nodes, 0u) << "partial RoPE kept its slice / concat";

    std::vector<float> xv(batch * heads * seq * head_size), cv(batch * seq * rotary), sv(batch * seq * rotary);
    for (auto& v : xv) v = dist(gen);
    for (auto& v : cv) v = dist(gen) / 4.f;
    for (auto& v : sv) v = dist(gen) / 4.f;

    const ov::Shape x_run_shape = with_transpose ? ov::Shape{batch, seq, heads, head_size} : ov::Shape{batch, heads, seq, head_size};
    const ov::Shape cs_run_shape{batch, seq, rotary};

    auto infer_and_get = [&](ov::CompiledModel& cm) {
        auto req = cm.create_infer_request();
        ov::Tensor xt(ov::element::f32, x_run_shape, xv.data());
        ov::Tensor ct(ov::element::f32, cs_run_shape, cv.data());
        ov::Tensor st(ov::element::f32, cs_run_shape, sv.data());
        req.set_input_tensor(0, xt);
        req.set_input_tensor(1, ct);
        req.set_input_tensor(2, st);
        req.infer();
        auto out = req.get_output_tensor(0);
        const float* data = out.data<float>();
        return std::vector<float>(data, data + out.get_size());
    };

    const auto got = infer_and_get(compiled);
    ASSERT_EQ(got.size(), xv.size());

    // Reference: standalone full-head RMSNorm followed by partial RotateHalf RoPE.
    const float tol = 2.5e-2f;
    for (size_t b = 0; b < batch; ++b) {
        for (size_t h = 0; h < heads; ++h) {
            for (size_t p = 0; p < seq; ++p) {
                const size_t in_base = with_transpose ? (((b * seq + p) * heads + h) * head_size) : (((b * heads + h) * seq + p) * head_size);
                const size_t out_base = ((b * heads + h) * seq + p) * head_size;
                const size_t cs = (b * seq + p) * rotary;

                float ss = 0.0f;
                for (size_t i = 0; i < head_size; ++i) {
                    ss += xv[in_base + i] * xv[in_base + i];
                }
                const float scale = 1.0f / std::sqrt(ss / static_cast<float>(head_size) + eps);
                std::vector<float> nr(head_size);
                for (size_t i = 0; i < head_size; ++i) {
                    nr[i] = xv[in_base + i] * scale * gv[i];
                }
                for (size_t i = 0; i < head_size; ++i) {
                    float expected;
                    if (i < half) {
                        expected = cv[cs + i] * nr[i] - sv[cs + i] * nr[i + half];
                    } else if (i < rotary) {
                        expected = cv[cs + i] * nr[i] + sv[cs + i] * nr[i - half];
                    } else {
                        expected = nr[i];
                    }
                    const float diff = std::abs(got[out_base + i] - expected);
                    ASSERT_LE(diff, std::max(tol, std::abs(expected) * 0.04f))
                        << "b=" << b << " h=" << h << " p=" << p << " i=" << i
                        << " got=" << got[out_base + i] << " expected=" << expected;
                }
            }
        }
    }

    if (test_cache_roundtrip) {
        std::stringstream ss;
        compiled.export_model(ss);
        auto imported = core.import_model(ss, "GPU");
        const auto got_cached = infer_and_get(imported);
        ASSERT_EQ(got_cached.size(), got.size());
        for (size_t i = 0; i < got.size(); ++i) {
            ASSERT_EQ(got_cached[i], got[i]) << "Cache round-trip mismatch at i=" << i;
        }
    }
}

TEST(rope_gpu_partial_rms_model, f16_head256_rotary64_decode_and_cache) {
    run_partial_rms_rope_model(256, 64, 1, false, false, true);
}

TEST(rope_gpu_partial_rms_model, f16_head256_rotary64_prefill_dynamic_transposed) {
    run_partial_rms_rope_model(256, 64, 7, true, true, true);
}

TEST(rope_gpu_partial_rms_model, f16_head128_rotary32) {
    run_partial_rms_rope_model(128, 32, 5, false, false, false);
}

TEST(rope_gpu_partial_rms_model, f16_head72_rotary64_unaligned_tail) {
    run_partial_rms_rope_model(72, 64, 5, false, false, false);
}

TEST(rope_gpu_fused_rms, validate_impl_rejects_invalid_fused_configs) {
    auto& engine = get_test_engine();
    ExecutionConfig cfg = get_test_default_config(engine);
    cfg.set_property(ov::intel_gpu::allow_new_shape_infer(true));

    auto make_config = [](size_t head_size, size_t rotary_ndims) {
        ov::op::internal::RoPE::Config config;
        config.head_cnt = 4;
        config.head_size = head_size;
        config.rotary_ndims = rotary_ndims;
        return config;
    };

    // Gamma element count smaller than static head_size must be rejected before kernel execution.
    {
        auto gamma = engine.allocate_memory({ov::PartialShape{64}, data_types::f16, format::bfyx});
        topology topo(input_layout("input", layout{ov::PartialShape{1, 4, 2, 256}, data_types::f16, format::bfyx}),
                      input_layout("cos", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      input_layout("sin", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      data("gamma", gamma),
                      rope("rope",
                           {input_info("input"), input_info("cos"), input_info("sin"), input_info("gamma")},
                           make_config(256, 64),
                           0,
                           true,
                           1e-6f));
        EXPECT_ANY_THROW(get_network(engine, topo, cfg, get_test_stream_ptr(), false));
    }

    // Mismatched sin precision (f16 input with f32 sin) must be rejected.
    {
        auto gamma = engine.allocate_memory({ov::PartialShape{256}, data_types::f16, format::bfyx});
        topology topo(input_layout("input", layout{ov::PartialShape{1, 4, 2, 256}, data_types::f16, format::bfyx}),
                      input_layout("cos", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      input_layout("sin", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f32, format::bfyx}),
                      data("gamma", gamma),
                      rope("rope",
                           {input_info("input"), input_info("cos"), input_info("sin"), input_info("gamma")},
                           make_config(256, 64),
                           0,
                           true,
                           1e-6f));
        EXPECT_ANY_THROW(get_network(engine, topo, cfg, get_test_stream_ptr(), false));
    }

    // Mismatched input/cos precision (f32 input with f16 cos/sin) must be rejected.
    {
        auto gamma = engine.allocate_memory({ov::PartialShape{256}, data_types::f32, format::bfyx});
        topology topo(input_layout("input", layout{ov::PartialShape{1, 4, 2, 256}, data_types::f32, format::bfyx}),
                      input_layout("cos", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      input_layout("sin", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      data("gamma", gamma),
                      rope("rope",
                           {input_info("input"), input_info("cos"), input_info("sin"), input_info("gamma")},
                           make_config(256, 64),
                           0,
                           true,
                           1e-6f));
        EXPECT_ANY_THROW(get_network(engine, topo, cfg, get_test_stream_ptr(), false));
    }

    // Mismatched input/output precision (f16 input with f32 output) must be rejected.
    {
        auto gamma = engine.allocate_memory({ov::PartialShape{256}, data_types::f16, format::bfyx});
        auto rope_prim = rope("rope",
                              {input_info("input"), input_info("cos"), input_info("sin"), input_info("gamma")},
                              make_config(256, 64),
                              0,
                              true,
                              1e-6f);
        rope_prim.output_data_types = {optional_data_type{data_types::f32}};
        topology topo(input_layout("input", layout{ov::PartialShape{1, 4, 2, 256}, data_types::f16, format::bfyx}),
                      input_layout("cos", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      input_layout("sin", layout{ov::PartialShape{1, 1, 2, 64}, data_types::f16, format::bfyx}),
                      data("gamma", gamma),
                      rope_prim);
        EXPECT_ANY_THROW(get_network(engine, topo, cfg, get_test_stream_ptr(), false));
    }
}
