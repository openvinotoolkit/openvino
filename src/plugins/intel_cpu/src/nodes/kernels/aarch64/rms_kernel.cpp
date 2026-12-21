// Copyright (C) 2026 FUJITSU LIMITED
// SPDX-License-Identifier: Apache-2.0
//

#include "rms_kernel.hpp"

#include <arm_neon.h>

#include <cmath>
#include <cstddef>

#include "openvino/core/type/float16.hpp"

namespace ov::intel_cpu::kernel {

static inline float32x4_t load_f32x4(const float* src) {
    return vld1q_f32(src);
}

static inline float32x4_t load_f32x4(const ov::float16* src) {
    return vcvt_f32_f16(vld1_f16(reinterpret_cast<const ::float16_t*>(src)));
}

static inline void load_f32x8(const float* src, float32x4_t& lo, float32x4_t& hi) {
    lo = vld1q_f32(src);
    hi = vld1q_f32(src + 4);
}

static inline void load_f32x8(const ov::float16* src, float32x4_t& lo, float32x4_t& hi) {
    const float16x8_t v = vld1q_f16(reinterpret_cast<const ::float16_t*>(src));
    lo = vcvt_f32_f16(vget_low_f16(v));
    hi = vcvt_high_f32_f16(v);
}

static inline void store_f32x4(float* dst, float32x4_t v) {
    vst1q_f32(dst, v);
}

static inline void store_f32x4(ov::float16* dst, float32x4_t v) {
    vst1_f16(reinterpret_cast<::float16_t*>(dst), vcvt_f16_f32(v));
}

static inline void store_f32x8(float* dst, float32x4_t lo, float32x4_t hi) {
    vst1q_f32(dst, lo);
    vst1q_f32(dst + 4, hi);
}

static inline void store_f32x8(ov::float16* dst, float32x4_t lo, float32x4_t hi) {
    vst1q_f16(reinterpret_cast<::float16_t*>(dst), vcvt_high_f16_f32(vcvt_f16_f32(lo), hi));
}

// dst = (src * rsqrt) * gain, gain = scale[i] when per_channel_scale, else scale[0]; applying the gain after the
// normalization keeps a large scalar gain from overflowing rsqrt * gain
template <bool per_channel_scale, typename T>
static void scale_row(const T* src, T* dst, const float* scale, size_t data_size, float rsqrt) {
    const float32x4_t vrsqrt = vdupq_n_f32(rsqrt);
    const float32x4_t vgain = vdupq_n_f32(scale[0]);
    auto gain = [&](size_t j) {
        if constexpr (per_channel_scale) {
            return vld1q_f32(scale + j);
        } else {
            return vgain;
        }
    };
    size_t i = 0;
    for (; i + 16 <= data_size; i += 16) {
        float32x4_t v0, v1, v2, v3;
        load_f32x8(src + i, v0, v1);
        load_f32x8(src + i + 8, v2, v3);
        v0 = vmulq_f32(vmulq_f32(v0, vrsqrt), gain(i));
        v1 = vmulq_f32(vmulq_f32(v1, vrsqrt), gain(i + 4));
        v2 = vmulq_f32(vmulq_f32(v2, vrsqrt), gain(i + 8));
        v3 = vmulq_f32(vmulq_f32(v3, vrsqrt), gain(i + 12));
        store_f32x8(dst + i, v0, v1);
        store_f32x8(dst + i + 8, v2, v3);
    }
    for (; i + 4 <= data_size; i += 4) {
        store_f32x4(dst + i, vmulq_f32(vmulq_f32(load_f32x4(src + i), vrsqrt), gain(i)));
    }
    for (; i < data_size; i++) {
        const float g = per_channel_scale ? scale[i] : scale[0];
        dst[i] = static_cast<T>((static_cast<float>(src[i]) * rsqrt) * g);
    }
}

template <typename T>
void rms_norm_row(const T* src, T* dst, const float* scale, size_t data_size, size_t scale_size, float eps) {
    float32x4_t sum0 = vdupq_n_f32(0.0F);
    float32x4_t sum1 = vdupq_n_f32(0.0F);
    float32x4_t sum2 = vdupq_n_f32(0.0F);
    float32x4_t sum3 = vdupq_n_f32(0.0F);
    size_t i = 0;
    for (; i + 16 <= data_size; i += 16) {
        float32x4_t v0, v1, v2, v3;
        load_f32x8(src + i, v0, v1);
        load_f32x8(src + i + 8, v2, v3);
        sum0 = vfmaq_f32(sum0, v0, v0);
        sum1 = vfmaq_f32(sum1, v1, v1);
        sum2 = vfmaq_f32(sum2, v2, v2);
        sum3 = vfmaq_f32(sum3, v3, v3);
    }
    for (; i + 4 <= data_size; i += 4) {
        const float32x4_t v = load_f32x4(src + i);
        sum0 = vfmaq_f32(sum0, v, v);
    }
    float sum = vaddvq_f32(vaddq_f32(vaddq_f32(sum0, sum1), vaddq_f32(sum2, sum3)));
    for (; i < data_size; i++) {
        const auto v = static_cast<float>(src[i]);
        sum += v * v;
    }

    // keep the exact sqrt + div like the x64 kernel: vrsqrte is an approximation and has accuracy issues
    const float rsqrt = 1.0F / std::sqrt(sum * (1.0F / data_size) + eps);
    if (scale_size == 1) {
        scale_row<false>(src, dst, scale, data_size, rsqrt);
    } else {
        scale_row<true>(src, dst, scale, data_size, rsqrt);
    }
}

template void rms_norm_row<float>(const float*, float*, const float*, size_t, size_t, float);
template void rms_norm_row<ov::float16>(const ov::float16*, ov::float16*, const float*, size_t, size_t, float);

}  // namespace ov::intel_cpu::kernel
