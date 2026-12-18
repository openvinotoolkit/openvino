// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "openvino/core/except.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "selective_build.h"
#include "utils/general_utils.h"
#include "utils/plain_tensor.hpp"

#if defined(HAVE_AVX2) || defined(HAVE_AVX512F)
#    include <immintrin.h>
#endif

#include "common.hpp"
#include "mha_single_token.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "softmax_kernel.hpp"

#if defined(OPENVINO_ARCH_ARM64)
#    include <arm_neon.h>

#    include <array>
#endif

namespace ov::Extensions::Cpu::XARCH {

using namespace ov;

template <typename TA, typename TB>
static void cvt_copy(TA* dst, TB* src, size_t n) {
    size_t i = 0;
#if defined(HAVE_AVX512F)
    for (; i + vec_len_f32_avx512 <= n; i += vec_len_f32_avx512) {
        auto vb = mm512_uni_loadu_ps(src + i);
        mm512_uni_storeu_ps(dst + i, vb);
    }
#elif defined(HAVE_AVX2)
    for (; i + vec_len_f32_avx2 <= n; i += vec_len_f32_avx2) {
        auto vb = mm256_uni_loadu_ps(src + i);
        mm256_uni_storeu_ps(dst + i, vb);
    }
#endif
    for (; i < n; i++) {
        dst[i] = src[i];
    }
}

#if defined(OPENVINO_ARCH_ARM64)
#    if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#        if defined(HAVE_SVE)
template <>
void cvt_copy(ov::float16* dst, ov::float16* src, size_t n) {
    size_t i = 0;
    size_t inc = vec_len_f16_sve();
    svbool_t pg = svptrue_b16();

    while (i < n) {
        if (n - i < vec_len_f16_sve()) {
            inc = n - i;
            pg = svwhilelt_b16(0, static_cast<int>(inc));
        }
        svfloat16_t b1 = svld1_f16(pg, reinterpret_cast<const float16_t*>(src + i));
        svst1_f16(pg, reinterpret_cast<float16_t*>(dst + i), b1);
        i += inc;
    }
}
#        else   // NEON
template <>
void cvt_copy(ov::float16* dst, ov::float16* src, size_t n) {
    size_t i = 0;
    for (; i + vec_len_f16_neon <= n; i += vec_len_f16_neon) {
        auto vb1 = vld1q_f16(reinterpret_cast<const float16_t*>(src + i));
        vst1q_f16(reinterpret_cast<float16_t*>(dst + i), vb1);
    }
    for (; i < n; i++) {
        dst[i] = src[i];
    }
}
#        endif  // defined(HAVE_SVE)
#    endif      // defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)

#    if defined(HAVE_SVE)
template <>
void cvt_copy(float* dst, float* src, size_t n) {
    size_t i = 0;
    auto _dst = reinterpret_cast<float32_t*>(dst);
    size_t inc = vec_len_f32_sve();
    svbool_t pg = svptrue_b32();

    while (i < n) {
        if (n - i < vec_len_f32_sve()) {
            inc = n - i;
            pg = svwhilelt_b32(0, static_cast<int>(inc));
        }
        svfloat32_t b1 = svld1_f32(pg, src + i);
        svst1_f32(pg, _dst + i, b1);
        i += inc;
    }
}
#    else   // NEON
template <>
void cvt_copy(float* dst, float* src, size_t n) {
    size_t i = 0;
    for (; i + vec_len_f32_neon <= n; i += vec_len_f32_neon) {
        float32x4_t vb1 = loadq_f32(src + i);
        storeq_f32(dst + i, vb1);
    }
    for (; i < n; i++) {
        dst[i] = src[i];
    }
}
#    endif  // defined(HAVE_SVE)
#endif      // defined(OPENVINO_ARCH_ARM64)

template <typename T>
static void attn_acc_value(float* out, float weight, T* v, size_t S, float* scale, float* zp, size_t group_size) {
    size_t i = 0;
#if defined(HAVE_AVX512F)
    auto attn_w_vec_fp32 = _mm512_set1_ps(weight);
    for (; i + vec_len_f32_avx512 <= S; i += vec_len_f32_avx512) {
        auto v_value = mm512_uni_loadu_ps(v + i);
        auto v_out = mm512_uni_loadu_ps(out + i);
        v_out = _mm512_fmadd_ps(attn_w_vec_fp32, v_value, v_out);
        _mm512_storeu_ps(out + i, v_out);
    }
#elif defined(HAVE_AVX2)
    auto attn_w_vec_fp32 = _mm256_set1_ps(weight);
    for (; i + vec_len_f32_avx2 <= S; i += vec_len_f32_avx2) {
        auto v_value = mm256_uni_loadu_ps(v + i);
        auto v_out = mm256_uni_loadu_ps(out + i);
        v_out = _mm256_fmadd_ps(attn_w_vec_fp32, v_value, v_out);
        mm256_uni_storeu_ps(out + i, v_out);
    }
#elif defined(OPENVINO_ARCH_ARM64)
#    if defined(HAVE_SVE)
    auto _v = reinterpret_cast<float32_t*>(v);
    svfloat32_t attn_w_vec_fp32 = svdup_n_f32(weight);
    size_t inc = vec_len_f32_sve();
    svbool_t pg = svptrue_b32();

    while (i < S) {
        if (S - i < vec_len_f32_sve()) {
            inc = S - i;
            pg = svwhilelt_b32(0, static_cast<int>(inc));
        }
        svfloat32_t v_value = svld1_f32(pg, _v + i);
        svfloat32_t v_out = svld1_f32(pg, out + i);

        // svmla with merging to preserve inactive lane values when there's ...
        // fewer than vec_len elements left
        v_out = svmla_f32_m(pg, v_out, attn_w_vec_fp32, v_value);
        svst1_f32(pg, out + i, v_out);
        i += inc;
    }
#    else
    float32x4_t attn_w_vec_fp32 = vdupq_n_f32(weight);
    for (; i + vec_len_f32_neon <= S; i += vec_len_f32_neon) {
        float32x4_t v_value = loadq_f32(v + i);
        float32x4_t v_out = loadq_f32(out + i);
        v_out = vmlaq_f32(v_out, attn_w_vec_fp32, v_value);
        storeq_f32(out + i, v_out);
    }
#    endif
#endif
    for (; i < S; i++) {
        out[i] += weight * v[i];
    }
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
template <typename T>
static void
attn_acc_value(ov::float16* out, ov::float16 weight, T* v, size_t S, float* scale, float* zp, size_t group_size) {
    size_t i = 0;
    auto _v = reinterpret_cast<float16_t*>(v);
    auto _out = reinterpret_cast<float16_t*>(out);

#    if defined(HAVE_SVE)
    svfloat16_t attn_w_vec_fp16 = svdup_n_f16(weight);
    svbool_t pg = svptrue_b16();
    size_t inc = vec_len_f16_sve();

    while (i < S) {
        if (S - i < vec_len_f16_sve()) {
            inc = S - i;
            pg = svwhilelt_b16(0, static_cast<int>(inc));
        }
        svfloat16_t v_value = svld1_f16(pg, _v + i);
        svfloat16_t v_out = svld1_f16(pg, _out + i);

        v_out = svmla_f16_m(pg, v_out, attn_w_vec_fp16, v_value);
        svst1_f16(pg, _out + i, v_out);
        i += inc;
    }
#    elif defined(HAVE_NEON_FP16)
    auto attn_w_vec_fp16 = vdupq_n_f16(weight);
    for (; i + vec_len_f16_neon <= S; i += vec_len_f16_neon) {
        auto v_value = vld1q_f16(_v + i);
        auto v_out = vld1q_f16(_out + i);
        v_out = vfmaq_f16(v_out, attn_w_vec_fp16, v_value);
        vst1q_f16(_out + i, v_out);
    }
#    else
    (void)_v;
    (void)_out;
#    endif
    for (; i < S; i++) {
        out[i] += weight * v[i];
    }
}

static void
attn_acc_value(ov::float16* out, ov::float16 weight, uint8_t* v, size_t S, float* scale, float* zp, size_t group_size) {
    size_t group_id = 0;
    while (group_id < S / group_size) {
        size_t i = 0;
        float16_t group_scale = *(scale + group_id * 2);
        float16_t group_zp = *(zp + group_id * 2);
        size_t offset = group_id * group_size;

#    if defined(HAVE_SVE)
        float16_t* _out = reinterpret_cast<float16_t*>(out);
        auto v_group_zp = svdup_n_f16(group_zp);
        auto v_weighed_group_scale = svdup_n_f16(weight * group_scale);
        auto pg_b08 = svptrue_b8();
        for (; i + svcntb() <= group_size; i += svcntb()) {
            auto v_a = svld1_u8(pg_b08, v + offset + i);
            auto v_a_low = svunpklo_u16(v_a);
            auto v_a_high = svunpkhi_u16(v_a);
            auto v_a_low_f16 = svcvt_f16_u16_x(pg_b08, v_a_low);
            auto v_a_high_f16 = svcvt_f16_u16_x(pg_b08, v_a_high);

            v_a_low_f16 = svsub_f16_x(pg_b08, v_a_low_f16, v_group_zp);
            v_a_low_f16 = svmul_f16_x(pg_b08, v_a_low_f16, v_weighed_group_scale);
            v_a_high_f16 = svsub_f16_x(pg_b08, v_a_high_f16, v_group_zp);
            v_a_high_f16 = svmul_f16_x(pg_b08, v_a_high_f16, v_weighed_group_scale);

            auto v_out_low = svld1_f16(pg_b08, _out + offset + i);
            auto v_out_high = svld1_f16(pg_b08, _out + offset + i + svcnth());
            svst1(pg_b08, _out + offset + i, svadd_f16_x(pg_b08, v_out_low, v_a_low_f16));
            svst1(pg_b08, _out + offset + i + svcnth(), svadd_f16_x(pg_b08, v_out_high, v_a_high_f16));
        }
#    elif defined(HAVE_NEON_FP16)
        float16_t* _out = reinterpret_cast<float16_t*>(out);
        float16x8_t v_group_zp = vdupq_n_f16(group_zp);
        float16x8_t v_weighed_group_scale = vdupq_n_f16(weight * group_scale);

        for (; i + 16 <= group_size; i += 16) {
            uint8x16_t v_u8 = vld1q_u8(v + offset + i);

            uint16x8_t v_u16_lo = vmovl_u8(vget_low_u8(v_u8));
            uint16x8_t v_u16_hi = vmovl_u8(vget_high_u8(v_u8));

            float16x8_t v_f16_lo = vcvtq_f16_u16(v_u16_lo);
            float16x8_t v_f16_hi = vcvtq_f16_u16(v_u16_hi);

            v_f16_lo = vsubq_f16(v_f16_lo, v_group_zp);
            v_f16_hi = vsubq_f16(v_f16_hi, v_group_zp);
            v_f16_lo = vmulq_f16(v_f16_lo, v_weighed_group_scale);
            v_f16_hi = vmulq_f16(v_f16_hi, v_weighed_group_scale);

            auto v_out_lo = vld1q_f16(_out + offset + i);
            auto v_out_hi = vld1q_f16(_out + offset + i + 8);

            vst1q_f16(_out + offset + i, vaddq_f16(v_out_lo, v_f16_lo));
            vst1q_f16(_out + offset + i + 8, vaddq_f16(v_out_hi, v_f16_hi));
        }
#    endif

        for (; i < group_size; i++) {
            out[offset + i] += weight * (v[offset + i] - group_zp) * group_scale;
        }
        group_id += 1;
    }
}
#endif

static void attn_acc_value(float* out, float weight, uint8_t* v, size_t S, float* scale, float* zp, size_t group_size) {
    size_t group_id = 0;
    while (group_id < S / group_size) {
        size_t i = 0;
        float group_scale = *(scale + group_id * 2);
        float group_zp = *(zp + group_id * 2);
        size_t offset = group_id * group_size;
#if defined(HAVE_AVX512F)
        auto attn_w_vec_fp32 = _mm512_set1_ps(weight * group_scale);
        auto v_zp = _mm512_set1_ps(group_zp);
        for (; i + 4 * vec_len_f32_avx512 <= group_size; i += 4 * vec_len_f32_avx512) {
            auto v0_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i));
            auto v1_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx512));
            auto v2_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx512 * 2));
            auto v3_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx512 * 3));

            auto v0_out = mm512_uni_loadu_ps(out + offset + i);
            auto v1_out = mm512_uni_loadu_ps(out + offset + i + vec_len_f32_avx512);
            auto v2_out = mm512_uni_loadu_ps(out + offset + i + vec_len_f32_avx512 * 2);
            auto v3_out = mm512_uni_loadu_ps(out + offset + i + vec_len_f32_avx512 * 3);

            auto v0_256 = _mm512_cvtepu8_epi32(v0_128);
            auto v1_256 = _mm512_cvtepu8_epi32(v1_128);
            auto v2_256 = _mm512_cvtepu8_epi32(v2_128);
            auto v3_256 = _mm512_cvtepu8_epi32(v3_128);

            auto v0_value = _mm512_cvtepi32_ps(v0_256);
            auto v1_value = _mm512_cvtepi32_ps(v1_256);
            auto v2_value = _mm512_cvtepi32_ps(v2_256);
            auto v3_value = _mm512_cvtepi32_ps(v3_256);

            v0_value = _mm512_sub_ps(v0_value, v_zp);
            v1_value = _mm512_sub_ps(v1_value, v_zp);
            v2_value = _mm512_sub_ps(v2_value, v_zp);
            v3_value = _mm512_sub_ps(v3_value, v_zp);

            v0_out = _mm512_fmadd_ps(attn_w_vec_fp32, v0_value, v0_out);
            v1_out = _mm512_fmadd_ps(attn_w_vec_fp32, v1_value, v1_out);
            v2_out = _mm512_fmadd_ps(attn_w_vec_fp32, v2_value, v2_out);
            v3_out = _mm512_fmadd_ps(attn_w_vec_fp32, v3_value, v3_out);

            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 0, v0_out);
            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 1, v1_out);
            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 2, v2_out);
            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 3, v3_out);
        }
        if (i + 2 * vec_len_f32_avx512 <= group_size) {
            auto v0_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i));
            auto v1_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx512));

            auto v0_out = mm512_uni_loadu_ps(out + offset + i);
            auto v1_out = mm512_uni_loadu_ps(out + offset + i + vec_len_f32_avx512);

            auto v0_256 = _mm512_cvtepu8_epi32(v0_128);
            auto v1_256 = _mm512_cvtepu8_epi32(v1_128);

            auto v0_value = _mm512_cvtepi32_ps(v0_256);
            auto v1_value = _mm512_cvtepi32_ps(v1_256);

            v0_value = _mm512_sub_ps(v0_value, v_zp);
            v1_value = _mm512_sub_ps(v1_value, v_zp);

            v0_out = _mm512_fmadd_ps(attn_w_vec_fp32, v0_value, v0_out);
            v1_out = _mm512_fmadd_ps(attn_w_vec_fp32, v1_value, v1_out);

            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 0, v0_out);
            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 1, v1_out);
            i += 2 * vec_len_f32_avx512;
        }
        if (i + vec_len_f32_avx512 <= group_size) {
            auto v0_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(v + offset + i));
            auto v0_out = mm512_uni_loadu_ps(out + offset + i);
            auto v0_256 = _mm512_cvtepu8_epi32(v0_128);
            auto v0_value = _mm512_cvtepi32_ps(v0_256);
            v0_value = _mm512_sub_ps(v0_value, v_zp);
            v0_out = _mm512_fmadd_ps(attn_w_vec_fp32, v0_value, v0_out);
            mm512_uni_storeu_ps(out + offset + i + vec_len_f32_avx512 * 0, v0_out);
            i += vec_len_f32_avx512;
        }
#elif defined(HAVE_AVX2)
        auto attn_w_vec_fp32 = _mm256_set1_ps(weight * group_scale);
        auto v_zp = _mm256_set1_ps(group_zp);
        for (; i + 4 * vec_len_f32_avx2 <= group_size; i += 4 * vec_len_f32_avx2) {
            auto v0_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i));
            auto v1_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx2));
            auto v2_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx2 * 2));
            auto v3_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx2 * 3));

            auto v0_out = mm256_uni_loadu_ps(out + offset + i);
            auto v1_out = mm256_uni_loadu_ps(out + offset + i + vec_len_f32_avx2);
            auto v2_out = mm256_uni_loadu_ps(out + offset + i + vec_len_f32_avx2 * 2);
            auto v3_out = mm256_uni_loadu_ps(out + offset + i + vec_len_f32_avx2 * 3);

            auto v0_256 = _mm256_cvtepu8_epi32(v0_128);
            auto v1_256 = _mm256_cvtepu8_epi32(v1_128);
            auto v2_256 = _mm256_cvtepu8_epi32(v2_128);
            auto v3_256 = _mm256_cvtepu8_epi32(v3_128);

            auto v0_value = _mm256_cvtepi32_ps(v0_256);
            auto v1_value = _mm256_cvtepi32_ps(v1_256);
            auto v2_value = _mm256_cvtepi32_ps(v2_256);
            auto v3_value = _mm256_cvtepi32_ps(v3_256);

            v0_value = _mm256_sub_ps(v0_value, v_zp);
            v1_value = _mm256_sub_ps(v1_value, v_zp);
            v2_value = _mm256_sub_ps(v2_value, v_zp);
            v3_value = _mm256_sub_ps(v3_value, v_zp);

            v0_out = _mm256_fmadd_ps(attn_w_vec_fp32, v0_value, v0_out);
            v1_out = _mm256_fmadd_ps(attn_w_vec_fp32, v1_value, v1_out);
            v2_out = _mm256_fmadd_ps(attn_w_vec_fp32, v2_value, v2_out);
            v3_out = _mm256_fmadd_ps(attn_w_vec_fp32, v3_value, v3_out);

            mm256_uni_storeu_ps(out + offset + i + vec_len_f32_avx2 * 0, v0_out);
            mm256_uni_storeu_ps(out + offset + i + vec_len_f32_avx2 * 1, v1_out);
            mm256_uni_storeu_ps(out + offset + i + vec_len_f32_avx2 * 2, v2_out);
            mm256_uni_storeu_ps(out + offset + i + vec_len_f32_avx2 * 3, v3_out);
        }
        if (i + 2 * vec_len_f32_avx2 <= group_size) {
            auto v0_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i));
            auto v1_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i + vec_len_f32_avx2));

            auto v0_out = mm256_uni_loadu_ps(out + offset + i);
            auto v1_out = mm256_uni_loadu_ps(out + offset + i + vec_len_f32_avx2);

            auto v0_256 = _mm256_cvtepu8_epi32(v0_128);
            auto v1_256 = _mm256_cvtepu8_epi32(v1_128);

            auto v0_value = _mm256_cvtepi32_ps(v0_256);
            auto v1_value = _mm256_cvtepi32_ps(v1_256);

            v0_value = _mm256_sub_ps(v0_value, v_zp);
            v1_value = _mm256_sub_ps(v1_value, v_zp);

            v0_out = _mm256_fmadd_ps(attn_w_vec_fp32, v0_value, v0_out);
            v1_out = _mm256_fmadd_ps(attn_w_vec_fp32, v1_value, v1_out);

            mm256_uni_storeu_ps(out + offset + i + vec_len_f32_avx2 * 0, v0_out);
            mm256_uni_storeu_ps(out + offset + i + vec_len_f32_avx2 * 1, v1_out);
            i += 2 * vec_len_f32_avx2;
        }
        if (i + vec_len_f32_avx2 <= group_size) {
            auto v0_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(v + offset + i));
            auto v0_out = mm256_uni_loadu_ps(out + offset + i);
            auto v0_256 = _mm256_cvtepu8_epi32(v0_128);
            auto v0_value = _mm256_cvtepi32_ps(v0_256);
            v0_value = _mm256_sub_ps(v0_value, v_zp);
            v0_out = _mm256_fmadd_ps(attn_w_vec_fp32, v0_value, v0_out);
            mm256_uni_storeu_ps(out + offset + i, v0_out);
            i += vec_len_f32_avx2;
        }
#elif defined(OPENVINO_ARCH_ARM64)
        float32x4_t v_group_zp = vdupq_n_f32(group_zp);
        float32x4_t v_scaled_weight = vdupq_n_f32(group_scale * weight);
        for (; i + 16 <= group_size; i += 16) {
            uint8x16_t v_u8 = vld1q_u8(v + offset + i);

            uint16x8_t v_u16_lo = vmovl_u8(vget_low_u8(v_u8));
            uint16x8_t v_u16_hi = vmovl_u8(vget_high_u8(v_u8));

            uint32x4_t v_u32_0 = vmovl_u16(vget_low_u16(v_u16_lo));
            uint32x4_t v_u32_1 = vmovl_u16(vget_high_u16(v_u16_lo));
            uint32x4_t v_u32_2 = vmovl_u16(vget_low_u16(v_u16_hi));
            uint32x4_t v_u32_3 = vmovl_u16(vget_high_u16(v_u16_hi));

            float32x4_t v_f0 = vcvtq_f32_u32(v_u32_0);
            float32x4_t v_f1 = vcvtq_f32_u32(v_u32_1);
            float32x4_t v_f2 = vcvtq_f32_u32(v_u32_2);
            float32x4_t v_f3 = vcvtq_f32_u32(v_u32_3);

            v_f0 = vsubq_f32(v_f0, v_group_zp);
            v_f1 = vsubq_f32(v_f1, v_group_zp);
            v_f2 = vsubq_f32(v_f2, v_group_zp);
            v_f3 = vsubq_f32(v_f3, v_group_zp);

            v_f0 = vmulq_f32(v_f0, v_scaled_weight);
            v_f1 = vmulq_f32(v_f1, v_scaled_weight);
            v_f2 = vmulq_f32(v_f2, v_scaled_weight);
            v_f3 = vmulq_f32(v_f3, v_scaled_weight);

            float32x4_t v_old0 = vld1q_f32(out + offset + i + 0);
            float32x4_t v_old1 = vld1q_f32(out + offset + i + 4);
            float32x4_t v_old2 = vld1q_f32(out + offset + i + 8);
            float32x4_t v_old3 = vld1q_f32(out + offset + i + 12);

            v_f0 = vaddq_f32(v_f0, v_old0);
            v_f1 = vaddq_f32(v_f1, v_old1);
            v_f2 = vaddq_f32(v_f2, v_old2);
            v_f3 = vaddq_f32(v_f3, v_old3);

            vst1q_f32(out + offset + i + 0, v_f0);
            vst1q_f32(out + offset + i + 4, v_f1);
            vst1q_f32(out + offset + i + 8, v_f2);
            vst1q_f32(out + offset + i + 12, v_f3);
        }

#endif
        for (; i < group_size; i++) {
            out[offset + i] += weight * (v[offset + i] - group_zp) * group_scale;
        }
        group_id += 1;
    }
}

template <typename T>
void sum_q_head(T* a, size_t n, size_t group_size, float* out) {
    size_t group_id = 0;
    while (group_id < n / group_size) {
        float group_sum = 0.0F;
        size_t offset = group_id * group_size;
        size_t i = 0;
#if defined(HAVE_AVX512F)
        auto vsum0 = _mm512_set1_ps(0.0f);
        auto vsum1 = _mm512_set1_ps(0.0f);
        auto vsum2 = _mm512_set1_ps(0.0f);
        auto vsum3 = _mm512_set1_ps(0.0f);
        for (; i + 4 * vec_len_f32_avx512 <= group_size; i += vec_len_f32_avx512 * 4) {
            auto va0 = mm512_uni_loadu_ps(a + offset + i);
            auto va1 = mm512_uni_loadu_ps(a + offset + i + vec_len_f32_avx512);
            auto va2 = mm512_uni_loadu_ps(a + offset + i + vec_len_f32_avx512 * 2);
            auto va3 = mm512_uni_loadu_ps(a + offset + i + vec_len_f32_avx512 * 3);

            vsum0 = _mm512_add_ps(va0, vsum0);
            vsum1 = _mm512_add_ps(va1, vsum1);
            vsum2 = _mm512_add_ps(va2, vsum2);
            vsum3 = _mm512_add_ps(va3, vsum3);
        }
        if (i + 2 * vec_len_f32_avx512 <= group_size) {
            auto va0 = mm512_uni_loadu_ps(a + offset + i);
            auto va1 = mm512_uni_loadu_ps(a + offset + i + vec_len_f32_avx512);

            vsum0 = _mm512_add_ps(va0, vsum0);
            vsum1 = _mm512_add_ps(va1, vsum1);
            i += 2 * vec_len_f32_avx512;
        }
        if (i + vec_len_f32_avx512 <= group_size) {
            auto va0 = mm512_uni_loadu_ps(a + offset + i);
            vsum0 = _mm512_add_ps(va0, vsum0);
            i += vec_len_f32_avx512;
        }
        vsum0 = _mm512_add_ps(vsum0, vsum1);
        vsum2 = _mm512_add_ps(vsum2, vsum3);
        vsum0 = _mm512_add_ps(vsum0, vsum2);
        group_sum = _mm512_reduce_add_ps(vsum0);
#elif defined(HAVE_AVX2)
        auto vsum0 = _mm256_set1_ps(0.0f);
        auto vsum1 = _mm256_set1_ps(0.0f);
        auto vsum2 = _mm256_set1_ps(0.0f);
        auto vsum3 = _mm256_set1_ps(0.0f);
        for (; i + 4 * vec_len_f32_avx2 <= group_size; i += vec_len_f32_avx2 * 4) {
            auto va0 = mm256_uni_loadu_ps(a + offset + i);
            auto va1 = mm256_uni_loadu_ps(a + offset + i + vec_len_f32_avx2);
            auto va2 = mm256_uni_loadu_ps(a + offset + i + vec_len_f32_avx2 * 2);
            auto va3 = mm256_uni_loadu_ps(a + offset + i + vec_len_f32_avx2 * 3);

            vsum0 = _mm256_add_ps(va0, vsum0);
            vsum1 = _mm256_add_ps(va1, vsum1);
            vsum2 = _mm256_add_ps(va2, vsum2);
            vsum3 = _mm256_add_ps(va3, vsum3);
        }
        if (i + 2 * vec_len_f32_avx2 <= group_size) {
            auto va0 = mm256_uni_loadu_ps(a + offset + i);
            auto va1 = mm256_uni_loadu_ps(a + offset + i + vec_len_f32_avx2);

            vsum0 = _mm256_add_ps(va0, vsum0);
            vsum1 = _mm256_add_ps(va1, vsum1);
            i += 2 * vec_len_f32_avx2;
        }
        if (i + vec_len_f32_avx2 <= group_size) {
            auto va0 = mm256_uni_loadu_ps(a + offset + i);
            vsum0 = _mm256_add_ps(va0, vsum0);
            i += vec_len_f32_avx2;
        }
        vsum0 = _mm256_add_ps(vsum0, vsum1);
        vsum2 = _mm256_add_ps(vsum2, vsum3);
        vsum0 = _mm256_add_ps(vsum0, vsum2);
        hsum(vsum0);
        group_sum = _mm256_cvtss_f32(vsum0);
#elif defined(OPENVINO_ARCH_ARM64)
#    if defined(HAVE_SVE)
        svfloat32_t sum0 = svdup_n_f32(0.0f);
        svfloat32_t sum1 = svdup_n_f32(0.0f);
        svfloat32_t sum2 = svdup_n_f32(0.0f);
        svfloat32_t sum3 = svdup_n_f32(0.0f);
        svbool_t pg = svptrue_b32();
        auto vec_len = vec_len_f32_sve();

        for (; i + 4 * vec_len <= group_size; i += 4 * vec_len) {
            svfloat32_t a0 = svld1_f32(pg, a + offset + i);
            svfloat32_t a1 = svld1_f32(pg, a + offset + i + vec_len);
            svfloat32_t a2 = svld1_f32(pg, a + offset + i + vec_len * 2);
            svfloat32_t a3 = svld1_f32(pg, a + offset + i + vec_len * 3);

            sum0 = svadd_f32_z(pg, a0, sum0);
            sum1 = svadd_f32_z(pg, a1, sum1);
            sum2 = svadd_f32_z(pg, a2, sum2);
            sum3 = svadd_f32_z(pg, a3, sum3);
        }
        if (i + 2 * vec_len <= group_size) {
            svfloat32_t a0 = svld1_f32(pg, a + offset + i);
            svfloat32_t a1 = svld1_f32(pg, a + offset + i + vec_len);

            sum0 = svadd_f32_z(pg, a0, sum0);
            sum1 = svadd_f32_z(pg, a1, sum1);
            i += 2 * vec_len;
        }
        if (i + vec_len <= group_size) {
            svfloat32_t a0 = svld1_f32(pg, a + offset + i);
            sum0 = svadd_f32_z(pg, a0, sum0);
            i += vec_len;
        }
        // Process tail elements parallely as well (if any)
        if (i != group_size) {
            svbool_t pg_rem = svwhilelt_b32(0, static_cast<int>(group_size - i));
            svfloat32_t a0 = svld1_f32(pg_rem, a + offset + i);
            sum0 = svadd_f32_m(pg_rem, sum0, a0);
            i = group_size;
        }
        float32_t sum_0 = svaddv_f32(pg, sum0);
        float32_t sum_1 = svaddv_f32(pg, sum1);
        float32_t sum_2 = svaddv_f32(pg, sum2);
        float32_t sum_3 = svaddv_f32(pg, sum3);
        group_sum = static_cast<float>(sum_0 + sum_1 + sum_2 + sum_3);
#    else
        float32x4_t vsum0 = vdupq_n_f32(0.0f);
        float32x4_t vsum1 = vdupq_n_f32(0.0f);
        float32x4_t vsum2 = vdupq_n_f32(0.0f);
        float32x4_t vsum3 = vdupq_n_f32(0.0f);

        for (; i + 4 * vec_len_f32_neon <= group_size; i += vec_len_f32_neon * 4) {
            float32x4_t va0 = vld1q_f32(a + offset + i);
            float32x4_t va1 = vld1q_f32(a + offset + i + vec_len_f32_neon);
            float32x4_t va2 = vld1q_f32(a + offset + i + vec_len_f32_neon * 2);
            float32x4_t va3 = vld1q_f32(a + offset + i + vec_len_f32_neon * 3);

            vsum0 = vaddq_f32(va0, vsum0);
            vsum1 = vaddq_f32(va1, vsum1);
            vsum2 = vaddq_f32(va2, vsum2);
            vsum3 = vaddq_f32(va3, vsum3);
        }
        if (i + 2 * vec_len_f32_neon <= group_size) {
            float32x4_t va0 = vld1q_f32(a + offset + i);
            float32x4_t va1 = vld1q_f32(a + offset + i + vec_len_f32_neon);

            vsum0 = vaddq_f32(va0, vsum0);
            vsum1 = vaddq_f32(va1, vsum1);
            i += 2 * vec_len_f32_neon;
        }
        if (i + vec_len_f32_neon <= group_size) {
            float32x4_t va0 = vld1q_f32(a + offset + i);
            vsum0 = vaddq_f32(va0, vsum0);
            i += vec_len_f32_neon;
        }

        vsum0 = vaddq_f32(vsum0, vsum1);
        vsum2 = vaddq_f32(vsum2, vsum3);
        vsum0 = vaddq_f32(vsum0, vsum2);

        float32x2_t sum_low = vget_low_f32(vsum0);
        float32x2_t sum_high = vget_high_f32(vsum0);
        sum_low = vadd_f32(sum_low, sum_high);
        sum_low = vpadd_f32(sum_low, sum_low);
        group_sum = vget_lane_f32(sum_low, 0);
#    endif
#endif
        for (; i < group_size; i++) {
            float tmp = a[i + offset];
            group_sum += tmp;
        }
        out[group_id] = group_sum;
        group_id += 1;
    }
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
template <ov::element::Type_t KEY_PREC,
          std::enable_if_t<(ov::intel_cpu::any_of(KEY_PREC, ov::element::f16, ov::element::u8)), bool> = true>
static ov::float16
dot_product_fp16(ov::float16* a, void* b, size_t n, float* scale, float* zp, float* head_sum, size_t group_size) {
    size_t i = 0;
    ov::float16 sum = 0.0f;
    auto _a = reinterpret_cast<float16_t*>(a);

#    if defined(HAVE_SVE)
    if constexpr (KEY_PREC == ov::element::u8) {
        size_t group_id = 0;
        auto _b = reinterpret_cast<uint8_t*>(b);
        auto pg_b08 = svptrue_b8();
        auto pg_b16 = svptrue_b16();

        while (group_id < n / group_size) {
            i = 0;
            float16_t group_scale = *(scale + group_id * 2);
            float16_t group_zp = *(zp + group_id * 2);
            size_t offset = group_id * group_size;
            float16_t group_sum = 0.0f;

            svfloat16_t v_group_zp = svdup_n_f16(group_zp);
            auto v_group_sum = svdup_n_f16(0);

            for (; i + svcntb() <= group_size; i += svcntb()) {
                svfloat16_t a0 = svld1_f16(pg_b16, _a + i + offset);
                svfloat16_t a1 = svld1_f16(pg_b16, _a + i + offset + svcnth());

                svuint8_t v_b8 = svld1(pg_b08, _b + i + offset);
                auto b0 = svcvt_f16_x(pg_b16, svunpklo_u16(v_b8));
                auto b1 = svcvt_f16_x(pg_b16, svunpkhi_u16(v_b8));

                v_group_sum = svmla_f16_x(pg_b16, v_group_sum, a0, svsub_f16_x(pg_b16, b0, v_group_zp));
                v_group_sum = svmla_f16_x(pg_b16, v_group_sum, a1, svsub_f16_x(pg_b16, b1, v_group_zp));
            }
            group_sum += svaddv_f16(pg_b16, v_group_sum);
            for (; i < group_size; i++) {
                group_sum += _a[i + offset] * (_b[i + offset] - group_zp);
            }
            sum += group_scale * group_sum;
            group_id += 1;
        }
        return sum;
    } else {
        auto _b = reinterpret_cast<float16_t*>(b);
        svbool_t pg = svptrue_b16();
        svfloat16_t sum0 = svdup_n_f16(0.0f);
        svfloat16_t sum1 = svdup_n_f16(0.0f);
        svfloat16_t sum2 = svdup_n_f16(0.0f);
        svfloat16_t sum3 = svdup_n_f16(0.0f);
        auto vec_len = vec_len_f16_sve();

        for (; i + 4 * vec_len <= n; i += 4 * vec_len) {
            svfloat16_t a0 = svld1_f16(pg, _a + i);
            svfloat16_t a1 = svld1_f16(pg, _a + i + vec_len);
            svfloat16_t a2 = svld1_f16(pg, _a + i + vec_len * 2);
            svfloat16_t a3 = svld1_f16(pg, _a + i + vec_len * 3);

            svfloat16_t b0 = svld1_f16(pg, _b + i);
            svfloat16_t b1 = svld1_f16(pg, _b + i + vec_len);
            svfloat16_t b2 = svld1_f16(pg, _b + i + vec_len * 2);
            svfloat16_t b3 = svld1_f16(pg, _b + i + vec_len * 3);

            sum0 = svmla_f16_z(pg, sum0, a0, b0);
            sum1 = svmla_f16_z(pg, sum1, a1, b1);
            sum2 = svmla_f16_z(pg, sum2, a2, b2);
            sum3 = svmla_f16_z(pg, sum3, a3, b3);
        }
        if (i + 2 * vec_len <= n) {
            svfloat16_t a0 = svld1_f16(pg, _a + i);
            svfloat16_t a1 = svld1_f16(pg, _a + i + vec_len);

            svfloat16_t b0 = svld1_f16(pg, _b + i);
            svfloat16_t b1 = svld1_f16(pg, _b + i + vec_len);

            sum0 = svmla_f16_z(pg, sum0, a0, b0);
            sum1 = svmla_f16_z(pg, sum1, a1, b1);
            i += 2 * vec_len;
        }
        if (i + vec_len <= n) {
            svfloat16_t a0 = svld1_f16(pg, _a + i);
            svfloat16_t b0 = svld1_f16(pg, _b + i);
            sum0 = svmla_f16_z(pg, sum0, a0, b0);
            i += vec_len;
        }
        // Process the tail elements parallely as well (if any)
        if (i != n) {
            svbool_t pg_rem = svwhilelt_b16(0, static_cast<int>(n - i));
            svfloat16_t a0 = svld1_f16(pg_rem, _a + i);
            svfloat16_t b0 = svld1_f16(pg_rem, _b + i);
            sum0 = svmla_f16_m(pg_rem, sum0, a0, b0);
            i = n;
        }
        float16_t sum_0 = svaddv_f16(pg, sum0);
        float16_t sum_1 = svaddv_f16(pg, sum1);
        float16_t sum_2 = svaddv_f16(pg, sum2);
        float16_t sum_3 = svaddv_f16(pg, sum3);
        sum = static_cast<float>(sum_0 + sum_1 + sum_2 + sum_3);
        return sum;
    }

#    elif defined(HAVE_NEON_FP16)
    if constexpr (KEY_PREC == ov::element::u8) {
        auto _b = reinterpret_cast<uint8_t*>(b);
        size_t group_id = 0;

        while (group_id < n / group_size) {
            i = 0;
            float group_scale = *(scale + group_id * 2);
            float16_t group_zp = *(zp + group_id * 2);
            size_t offset = group_id * group_size;
            float group_sum = 0.0f;

            auto v_group_zp = vdupq_n_f16(group_zp);
            // Independent vector accumulators, reduced once per group.
            float32x4_t v_sum0 = vdupq_n_f32(0.0F);
            float32x4_t v_sum1 = vdupq_n_f32(0.0F);
            float32x4_t v_sum2 = vdupq_n_f32(0.0F);
            float32x4_t v_sum3 = vdupq_n_f32(0.0F);

            for (; i + 16 <= group_size; i += 16) {
                float16x8_t v_a_lo = vld1q_f16(_a + offset + i);
                float16x8_t v_a_hi = vld1q_f16(_a + offset + i + 8);

                uint8x16_t v_b_u8 = vld1q_u8(_b + offset + i);

                uint16x8_t v_b_u16_lo = vmovl_u8(vget_low_u8(v_b_u8));
                uint16x8_t v_b_u16_hi = vmovl_u8(vget_high_u8(v_b_u8));

                float16x8_t v_b_lo = vcvtq_f16_u16(v_b_u16_lo);
                float16x8_t v_b_hi = vcvtq_f16_u16(v_b_u16_hi);

                v_b_lo = vsubq_f16(v_b_lo, v_group_zp);
                v_b_hi = vsubq_f16(v_b_hi, v_group_zp);

                v_b_lo = vmulq_f16(v_b_lo, v_a_lo);
                v_b_hi = vmulq_f16(v_b_hi, v_a_hi);

                float32x4_t v_f0 = vcvt_f32_f16(vget_low_f16(v_b_lo));
                float32x4_t v_f1 = vcvt_f32_f16(vget_high_f16(v_b_lo));
                float32x4_t v_f2 = vcvt_f32_f16(vget_low_f16(v_b_hi));
                float32x4_t v_f3 = vcvt_f32_f16(vget_high_f16(v_b_hi));

                v_sum0 = vaddq_f32(v_sum0, v_f0);
                v_sum1 = vaddq_f32(v_sum1, v_f1);
                v_sum2 = vaddq_f32(v_sum2, v_f2);
                v_sum3 = vaddq_f32(v_sum3, v_f3);
            }
            group_sum += vaddvq_f32(vaddq_f32(vaddq_f32(v_sum0, v_sum1), vaddq_f32(v_sum2, v_sum3)));
            for (; i < group_size; i++) {
                group_sum += _a[i + offset] * (_b[i + offset] - group_zp);
            }
            sum += group_scale * group_sum;
            group_id += 1;
        }
        return sum;

    } else {
        auto _b = reinterpret_cast<float16_t*>(b);
        auto vsum0 = vdupq_n_f16(0.0f);
        auto vsum1 = vdupq_n_f16(0.0f);
        auto vsum2 = vdupq_n_f16(0.0f);
        auto vsum3 = vdupq_n_f16(0.0f);

        for (; i + 4 * vec_len_f16_neon <= n; i += vec_len_f16_neon * 4) {
            auto va0 = vld1q_f16(_a + i);
            auto va1 = vld1q_f16(_a + i + vec_len_f16_neon);
            auto va2 = vld1q_f16(_a + i + vec_len_f16_neon * 2);
            auto va3 = vld1q_f16(_a + i + vec_len_f16_neon * 3);

            auto vb0 = vld1q_f16(_b + i);
            auto vb1 = vld1q_f16(_b + i + vec_len_f16_neon);
            auto vb2 = vld1q_f16(_b + i + vec_len_f16_neon * 2);
            auto vb3 = vld1q_f16(_b + i + vec_len_f16_neon * 3);

            vsum0 = vfmaq_f16(vsum0, va0, vb0);
            vsum1 = vfmaq_f16(vsum1, va1, vb1);
            vsum2 = vfmaq_f16(vsum2, va2, vb2);
            vsum3 = vfmaq_f16(vsum3, va3, vb3);
        }
        if (i + 2 * vec_len_f16_neon <= n) {
            auto va0 = vld1q_f16(_a + i);
            auto va1 = vld1q_f16(_a + i + vec_len_f16_neon);

            auto vb0 = vld1q_f16(_b + i);
            auto vb1 = vld1q_f16(_b + i + vec_len_f16_neon);

            vsum0 = vfmaq_f16(vsum0, va0, vb0);
            vsum1 = vfmaq_f16(vsum1, va1, vb1);
            i += 2 * vec_len_f16_neon;
        }
        if (i + vec_len_f16_neon <= n) {
            auto va0 = vld1q_f16(_a + i);
            auto vb0 = vld1q_f16(_b + i);
            vsum0 = vfmaq_f16(vsum0, va0, vb0);
            i += vec_len_f16_neon;
        }

        vsum0 = vaddq_f16(vsum0, vsum1);
        vsum2 = vaddq_f16(vsum2, vsum3);
        vsum0 = vaddq_f16(vsum0, vsum2);

        sum = hsum(vsum0);

        for (; i < n; i++) {
            sum += _a[i] * _b[i];
        }
        return sum;
    }

#    else
    if constexpr (KEY_PREC == ov::element::u8) {
        size_t group_id = 0;
        auto _b = reinterpret_cast<uint8_t*>(b);
        while (group_id < n / group_size) {
            size_t offset = group_id * group_size;
            float16_t group_scale = *(scale + group_id * 2);
            float16_t group_zp = *(zp + group_id * 2);
            float16_t group_sum = 0.0f;
            i = 0;
            for (; i < group_size; i++) {
                group_sum += _a[i + offset] * (_b[i + offset] - group_zp);
            }
            sum += group_scale * group_sum;
            group_id += 1;
        }
        return sum;
    } else {
        auto _b = reinterpret_cast<float16_t*>(b);
        for (; i < n; i++) {
            sum += _a[i] * _b[i];
        }
        return sum;
    }
#    endif
}
#endif

template <typename TA>
static float dot_product_by_channel(TA* a,
                                    uint8_t* b,
                                    size_t n,
                                    const float* scale,
                                    const float* zp,
                                    [[maybe_unused]] size_t group_size) {
    float sum = 0.0f;
    size_t i = 0;
#if defined(HAVE_AVX512F)
    auto v512_sum0 = _mm512_set1_ps(0.0f);
    auto v512_sum1 = _mm512_set1_ps(0.0f);
    auto v512_sum2 = _mm512_set1_ps(0.0f);
    auto v512_sum3 = _mm512_set1_ps(0.0f);
    for (; i + 4 * vec_len_f32_avx512 <= n; i += vec_len_f32_avx512 * 4) {
        auto v0_zp = _mm512_loadu_ps(zp + i);
        auto v1_zp = _mm512_loadu_ps(zp + i + vec_len_f32_avx512);
        auto v2_zp = _mm512_loadu_ps(zp + i + vec_len_f32_avx512 * 2);
        auto v3_zp = _mm512_loadu_ps(zp + i + vec_len_f32_avx512 * 3);
        auto v0_scale = _mm512_loadu_ps(scale + i);
        auto v1_scale = _mm512_loadu_ps(scale + i + vec_len_f32_avx512);
        auto v2_scale = _mm512_loadu_ps(scale + i + vec_len_f32_avx512 * 2);
        auto v3_scale = _mm512_loadu_ps(scale + i + vec_len_f32_avx512 * 3);
        auto va0 = mm512_uni_loadu_ps(a + i);
        auto va1 = mm512_uni_loadu_ps(a + i + vec_len_f32_avx512);
        auto va2 = mm512_uni_loadu_ps(a + i + vec_len_f32_avx512 * 2);
        auto va3 = mm512_uni_loadu_ps(a + i + vec_len_f32_avx512 * 3);

        auto vb0_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i));
        auto vb1_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx512));
        auto vb2_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx512 * 2));
        auto vb3_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx512 * 3));

        auto vb0_256 = _mm512_cvtepu8_epi32(vb0_128);
        auto vb1_256 = _mm512_cvtepu8_epi32(vb1_128);
        auto vb2_256 = _mm512_cvtepu8_epi32(vb2_128);
        auto vb3_256 = _mm512_cvtepu8_epi32(vb3_128);

        auto vb0 = _mm512_cvtepi32_ps(vb0_256);
        auto vb1 = _mm512_cvtepi32_ps(vb1_256);
        auto vb2 = _mm512_cvtepi32_ps(vb2_256);
        auto vb3 = _mm512_cvtepi32_ps(vb3_256);

        vb0 = _mm512_sub_ps(vb0, v0_zp);
        vb1 = _mm512_sub_ps(vb1, v1_zp);
        vb2 = _mm512_sub_ps(vb2, v2_zp);
        vb3 = _mm512_sub_ps(vb3, v3_zp);

        vb0 = _mm512_mul_ps(vb0, v0_scale);
        vb1 = _mm512_mul_ps(vb1, v1_scale);
        vb2 = _mm512_mul_ps(vb2, v2_scale);
        vb3 = _mm512_mul_ps(vb3, v3_scale);

        v512_sum0 = _mm512_fmadd_ps(va0, vb0, v512_sum0);
        v512_sum1 = _mm512_fmadd_ps(va1, vb1, v512_sum1);
        v512_sum2 = _mm512_fmadd_ps(va2, vb2, v512_sum2);
        v512_sum3 = _mm512_fmadd_ps(va3, vb3, v512_sum3);
    }
    if (i + 2 * vec_len_f32_avx512 <= n) {
        auto v0_zp = _mm512_loadu_ps(zp + i);
        auto v1_zp = _mm512_loadu_ps(zp + i + vec_len_f32_avx512);
        auto v0_scale = _mm512_loadu_ps(scale + i);
        auto v1_scale = _mm512_loadu_ps(scale + i + vec_len_f32_avx512);

        auto va0 = mm512_uni_loadu_ps(a + i);
        auto va1 = mm512_uni_loadu_ps(a + i + vec_len_f32_avx512);

        auto vb0_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i));
        auto vb1_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx512));

        auto vb0_256 = _mm512_cvtepu8_epi32(vb0_128);
        auto vb1_256 = _mm512_cvtepu8_epi32(vb1_128);

        auto vb0 = _mm512_cvtepi32_ps(vb0_256);
        auto vb1 = _mm512_cvtepi32_ps(vb1_256);

        vb0 = _mm512_sub_ps(vb0, v0_zp);
        vb1 = _mm512_sub_ps(vb1, v1_zp);

        vb0 = _mm512_mul_ps(vb0, v0_scale);
        vb1 = _mm512_mul_ps(vb1, v1_scale);

        v512_sum0 = _mm512_fmadd_ps(va0, vb0, v512_sum0);
        v512_sum1 = _mm512_fmadd_ps(va1, vb1, v512_sum1);
        i += 2 * vec_len_f32_avx512;
    }
    if (i + vec_len_f32_avx512 <= n) {
        auto v0_zp = _mm512_loadu_ps(zp + i);
        auto v0_scale = _mm512_loadu_ps(scale + i);

        auto va0 = mm512_uni_loadu_ps(a + i);
        auto vb0_128 = _mm_loadu_si128(reinterpret_cast<__m128i*>(b + i));
        auto vb0_256 = _mm512_cvtepu8_epi32(vb0_128);
        auto vb0 = _mm512_cvtepi32_ps(vb0_256);
        vb0 = _mm512_sub_ps(vb0, v0_zp);
        vb0 = _mm512_mul_ps(vb0, v0_scale);
        v512_sum0 = _mm512_fmadd_ps(va0, vb0, v512_sum0);
        i += vec_len_f32_avx512;
    }
    v512_sum0 = _mm512_add_ps(v512_sum0, v512_sum1);
    v512_sum2 = _mm512_add_ps(v512_sum2, v512_sum3);
    v512_sum0 = _mm512_add_ps(v512_sum0, v512_sum2);
    sum += _mm512_reduce_add_ps(v512_sum0);
#endif
#if defined(HAVE_AVX2)
    auto vsum0 = _mm256_set1_ps(0.0f);
    auto vsum1 = _mm256_set1_ps(0.0f);
    auto vsum2 = _mm256_set1_ps(0.0f);
    auto vsum3 = _mm256_set1_ps(0.0f);
    for (; i + 4 * vec_len_f32_avx2 <= n; i += vec_len_f32_avx2 * 4) {
        auto v0_zp = _mm256_loadu_ps(zp + i);
        auto v1_zp = _mm256_loadu_ps(zp + i + vec_len_f32_avx2);
        auto v2_zp = _mm256_loadu_ps(zp + i + vec_len_f32_avx2 * 2);
        auto v3_zp = _mm256_loadu_ps(zp + i + vec_len_f32_avx2 * 3);
        auto v0_scale = _mm256_loadu_ps(scale + i);
        auto v1_scale = _mm256_loadu_ps(scale + i + vec_len_f32_avx2);
        auto v2_scale = _mm256_loadu_ps(scale + i + vec_len_f32_avx2 * 2);
        auto v3_scale = _mm256_loadu_ps(scale + i + vec_len_f32_avx2 * 3);

        auto va0 = mm256_uni_loadu_ps(a + i);
        auto va1 = mm256_uni_loadu_ps(a + i + vec_len_f32_avx2);
        auto va2 = mm256_uni_loadu_ps(a + i + vec_len_f32_avx2 * 2);
        auto va3 = mm256_uni_loadu_ps(a + i + vec_len_f32_avx2 * 3);

        auto vb0_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i));
        auto vb1_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx2));
        auto vb2_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx2 * 2));
        auto vb3_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx2 * 3));

        auto vb0_256 = _mm256_cvtepu8_epi32(vb0_128);
        auto vb1_256 = _mm256_cvtepu8_epi32(vb1_128);
        auto vb2_256 = _mm256_cvtepu8_epi32(vb2_128);
        auto vb3_256 = _mm256_cvtepu8_epi32(vb3_128);

        auto vb0 = _mm256_cvtepi32_ps(vb0_256);
        auto vb1 = _mm256_cvtepi32_ps(vb1_256);
        auto vb2 = _mm256_cvtepi32_ps(vb2_256);
        auto vb3 = _mm256_cvtepi32_ps(vb3_256);

        vb0 = _mm256_sub_ps(vb0, v0_zp);
        vb1 = _mm256_sub_ps(vb1, v1_zp);
        vb2 = _mm256_sub_ps(vb2, v2_zp);
        vb3 = _mm256_sub_ps(vb3, v3_zp);

        vb0 = _mm256_mul_ps(vb0, v0_scale);
        vb1 = _mm256_mul_ps(vb1, v1_scale);
        vb2 = _mm256_mul_ps(vb2, v2_scale);
        vb3 = _mm256_mul_ps(vb3, v3_scale);

        vsum0 = _mm256_fmadd_ps(va0, vb0, vsum0);
        vsum1 = _mm256_fmadd_ps(va1, vb1, vsum1);
        vsum2 = _mm256_fmadd_ps(va2, vb2, vsum2);
        vsum3 = _mm256_fmadd_ps(va3, vb3, vsum3);
    }
    if (i + 2 * vec_len_f32_avx2 <= n) {
        auto v0_zp = _mm256_loadu_ps(zp + i);
        auto v1_zp = _mm256_loadu_ps(zp + i + vec_len_f32_avx2);
        auto v0_scale = _mm256_loadu_ps(scale + i);
        auto v1_scale = _mm256_loadu_ps(scale + i + vec_len_f32_avx2);

        auto va0 = mm256_uni_loadu_ps(a + i);
        auto va1 = mm256_uni_loadu_ps(a + i + vec_len_f32_avx2);

        auto vb0_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i));
        auto vb1_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i + vec_len_f32_avx2));

        auto vb0_256 = _mm256_cvtepu8_epi32(vb0_128);
        auto vb1_256 = _mm256_cvtepu8_epi32(vb1_128);

        auto vb0 = _mm256_cvtepi32_ps(vb0_256);
        auto vb1 = _mm256_cvtepi32_ps(vb1_256);

        vb0 = _mm256_sub_ps(vb0, v0_zp);
        vb1 = _mm256_sub_ps(vb1, v1_zp);

        vb0 = _mm256_mul_ps(vb0, v0_scale);
        vb1 = _mm256_mul_ps(vb1, v1_scale);

        vsum0 = _mm256_fmadd_ps(va0, vb0, vsum0);
        vsum1 = _mm256_fmadd_ps(va1, vb1, vsum1);
        i += 2 * vec_len_f32_avx2;
    }
    if (i + vec_len_f32_avx2 <= n) {
        auto v0_zp = _mm256_loadu_ps(zp + i);
        auto v0_scale = _mm256_loadu_ps(scale + i);

        auto va0 = mm256_uni_loadu_ps(a + i);
        auto vb0_128 = _mm_loadl_epi64(reinterpret_cast<__m128i*>(b + i));
        auto vb0_256 = _mm256_cvtepu8_epi32(vb0_128);
        auto vb0 = _mm256_cvtepi32_ps(vb0_256);

        vb0 = _mm256_sub_ps(vb0, v0_zp);
        vb0 = _mm256_mul_ps(vb0, v0_scale);

        vsum0 = _mm256_fmadd_ps(va0, vb0, vsum0);
        i += vec_len_f32_avx2;
    }
    vsum0 = _mm256_add_ps(vsum0, vsum1);
    vsum2 = _mm256_add_ps(vsum2, vsum3);
    vsum0 = _mm256_add_ps(vsum0, vsum2);
    hsum(vsum0);
    sum += _mm256_cvtss_f32(vsum0);
#endif
    for (; i < n; i++) {
        sum += a[i] * (b[i] - zp[i]) * scale[i];
    }
    return sum;
}

template <typename T>
static void attn_reduce(T* dst, float* temp, size_t M, size_t S, size_t temp_stride) {
    size_t i = 0;
#if defined(HAVE_AVX512F)
    for (; i + vec_len_f32_avx512 <= S; i += vec_len_f32_avx512) {
        auto* src = temp + i;
        auto result_vec_fp32 = _mm512_setzero_ps();
        for (size_t m = 0; m < M; m++) {
            auto o_vec_fp32 = _mm512_loadu_ps(src);
            result_vec_fp32 = _mm512_add_ps(result_vec_fp32, o_vec_fp32);
            src += temp_stride;
        }
        // save to bf16
        mm512_uni_storeu_ps(dst + i, result_vec_fp32);
    }
#elif defined(HAVE_AVX2)
    for (; i + vec_len_f32_avx2 <= S; i += vec_len_f32_avx2) {
        auto* src = temp + i;
        auto result_vec_fp32 = _mm256_set1_ps(0.0f);
        for (size_t m = 0; m < M; m++) {
            auto o_vec_fp32 = mm256_uni_loadu_ps(src);
            result_vec_fp32 = _mm256_add_ps(result_vec_fp32, o_vec_fp32);
            src += temp_stride;
        }
        mm256_uni_storeu_ps(dst + i, result_vec_fp32);
    }
#elif defined(OPENVINO_ARCH_ARM64)
#    if defined(HAVE_SVE)
    auto _dst = reinterpret_cast<float32_t*>(dst);
    size_t inc = vec_len_f32_sve();
    svbool_t pg = svptrue_b32();

    while (i < S) {
        if (S - i < vec_len_f32_sve()) {
            inc = S - i;
            pg = svwhilelt_b32(0, static_cast<int>(inc));
        }
        auto* src = temp + i;
        auto result_vec_fp32 = svdup_n_f32(0.0f);

        for (size_t m = 0; m < M; m++) {
            auto o_vec_fp32 = svld1_f32(pg, src);
            result_vec_fp32 = svadd_f32_m(pg, result_vec_fp32, o_vec_fp32);
            src += temp_stride;
        }
        svst1_f32(pg, _dst + i, result_vec_fp32);
        i += inc;
    }
#    else
    for (; i + vec_len_f32_neon <= S; i += vec_len_f32_neon) {
        auto* src = temp + i;
        auto result_vec_fp32 = vdupq_n_f32(0.0f);
        for (size_t m = 0; m < M; m++) {
            auto o_vec_fp32 = loadq_f32(src);
            result_vec_fp32 = vaddq_f32(result_vec_fp32, o_vec_fp32);
            src += temp_stride;
        }
        storeq_f32(dst + i, result_vec_fp32);
    }
#    endif
#endif
    for (; i < S; i++) {
        auto* src = temp + i;
        float sum = 0.0F;
        // sum result from all threads partition
        for (size_t m = 0; m < M; m++) {
            sum += src[0];
            src += temp_stride;
        }
        dst[i] = sum;
    }
}

#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static void attn_reduce(ov::float16* dst, ov::float16* temp, size_t M, size_t S, size_t temp_stride) {
    size_t i = 0;
#    if defined(HAVE_SVE)
    svbool_t pg = svptrue_b16();

    for (; i + vec_len_f16_sve() <= S; i += vec_len_f16_sve()) {
        auto* src = temp + i;
        auto result_vec_fp16 = svdup_n_f16(0.0f);

        for (size_t m = 0; m < M; m++) {
            auto o_vec_fp16 = svld1_f16(pg, reinterpret_cast<float16_t*>(src));
            result_vec_fp16 = svadd_f16_m(pg, result_vec_fp16, o_vec_fp16);
            src += temp_stride;
        }
        svst1_f16(pg, reinterpret_cast<float16_t*>(dst + i), result_vec_fp16);
    }
#    elif defined(HAVE_NEON_FP16)
    for (; i + vec_len_f16_neon <= S; i += vec_len_f16_neon) {
        auto* src = temp + i;
        auto result_vec_fp16 = vdupq_n_f16(0.0f);
        for (size_t m = 0; m < M; m++) {
            auto o_vec_fp16 = vld1q_f16(reinterpret_cast<float16_t*>(src));
            result_vec_fp16 = vaddq_f16(result_vec_fp16, o_vec_fp16);
            src += temp_stride;
        }
        vst1q_f16(reinterpret_cast<float16_t*>(dst + i), result_vec_fp16);
    }
#    endif
    for (; i < S; i++) {
        auto* src = temp + i;
        float sum = 0.0f;
        // sum result from all threads partition
        for (size_t m = 0; m < M; m++) {
            sum += src[0];
            src += temp_stride;
        }
        dst[i] = sum;
    }
}
#endif

#if defined(OPENVINO_ARCH_ARM64)
// Grouped-query attention: the h_each_group_len query heads of a key/value head, and its q_len query tokens, read
// the same key and value rows. The helpers below dequantize each row once for a tile of up to 4 (token, head) rows:
// 4 rows x 4 f32x4 accumulators plus the 4 dequantized vectors fit in the 32 NEON registers.

// Loads 16 u8 values as 4 f32 vectors and subtracts the zero point.
static inline void dequant_u8x16(const uint8_t* src, float32x4_t zp, float32x4_t* out) {
    const uint8x16_t v_u8 = vld1q_u8(src);
    const uint16x8_t v_u16_lo = vmovl_u8(vget_low_u8(v_u8));
    const uint16x8_t v_u16_hi = vmovl_u8(vget_high_u8(v_u8));
    out[0] = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(v_u16_lo))), zp);
    out[1] = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(v_u16_lo))), zp);
    out[2] = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(v_u16_hi))), zp);
    out[3] = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(v_u16_hi))), zp);
}

// Dot products of R f32 query rows with one u8 key row, with the operations and summation order of the ARM64 u8
// dot_product of common.hpp, so each result equals that function's for the same row.
// scale_zp holds interleaved {scale, zero point} pairs, one per group of group_size elements.
template <size_t R>
static void dot_product_u8_rows(const float* const* q,
                                const uint8_t* k,
                                size_t n,
                                const float* scale_zp,
                                size_t group_size,
                                float* out) {
    float sum[R] = {};
    for (size_t group_id = 0; group_id < n / group_size; group_id++) {
        const float group_scale = scale_zp[group_id * 2];
        const float group_zp = scale_zp[group_id * 2 + 1];
        const size_t offset = group_id * group_size;
        float32x4_t acc[R][4];
        for (size_t r = 0; r < R; r++) {
            for (size_t j = 0; j < 4; j++) {
                acc[r][j] = vdupq_n_f32(0.0F);
            }
        }
        size_t i = 0;
        for (; i + 16 <= group_size; i += 16) {
            float32x4_t v_k[4];
            dequant_u8x16(k + offset + i, vdupq_n_f32(group_zp), v_k);
            for (size_t r = 0; r < R; r++) {
                for (size_t j = 0; j < 4; j++) {
                    acc[r][j] = vfmaq_f32(acc[r][j], v_k[j], vld1q_f32(q[r] + offset + i + 4 * j));
                }
            }
        }
        for (size_t r = 0; r < R; r++) {
            float group_sum = vaddvq_f32(vaddq_f32(vaddq_f32(acc[r][0], acc[r][1]), vaddq_f32(acc[r][2], acc[r][3])));
            for (size_t j = i; j < group_size; j++) {
                group_sum += q[r][offset + j] * (static_cast<float>(k[offset + j]) - group_zp);
            }
            sum[r] += group_scale * group_sum;
        }
    }
    for (size_t r = 0; r < R; r++) {
        out[r] = sum[r];
    }
}

// Accumulates one u8 value row into R output rows, out[r] += weight[r] * dequant(v), with the operations, order and
// 16-element step of attn_acc_value(float*, float, uint8_t*, ...), so each row's result equals that function's.
// scale_zp holds interleaved {scale, zero point} pairs.
template <size_t R>
static void attn_acc_value_u8_rows(float* const* out,
                                   const float* weight,
                                   const uint8_t* v,
                                   size_t S,
                                   const float* scale_zp,
                                   size_t group_size) {
    for (size_t group_id = 0; group_id < S / group_size; group_id++) {
        const float group_scale = scale_zp[group_id * 2];
        const float group_zp = scale_zp[group_id * 2 + 1];
        const size_t offset = group_id * group_size;
        float32x4_t v_scaled_weight[R];
        for (size_t r = 0; r < R; r++) {
            v_scaled_weight[r] = vdupq_n_f32(group_scale * weight[r]);
        }
        size_t i = 0;
        for (; i + 16 <= group_size; i += 16) {
            float32x4_t v_f[4];
            dequant_u8x16(v + offset + i, vdupq_n_f32(group_zp), v_f);
            for (size_t r = 0; r < R; r++) {
                float* dst = out[r] + offset + i;
                for (size_t j = 0; j < 4; j++) {
                    vst1q_f32(dst + 4 * j, vaddq_f32(vmulq_f32(v_f[j], v_scaled_weight[r]), vld1q_f32(dst + 4 * j)));
                }
            }
        }
        for (size_t r = 0; r < R; r++) {
            for (size_t j = i; j < group_size; j++) {
                out[r][offset + j] += weight[r] * (static_cast<float>(v[offset + j]) - group_zp) * group_scale;
            }
        }
    }
}

#    if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
// f16 outputs, with the per-element operations of attn_acc_value(ov::float16*, ov::float16, uint8_t*, ...) and its
// step (svcntb() with SVE, 16 with NEON_FP16), so each element takes the same vector or scalar path on every vector
// length. One difference: the vector loop rounds weight * group_scale to f16 with the hardware conversion, while
// attn_acc_value uses ov::float16(float), which mis-rounds some f16 subnormals (#38797).
template <size_t R>
static void attn_acc_value_u8_rows(ov::float16* const* out,
                                   const ov::float16* weight,
                                   const uint8_t* v,
                                   size_t S,
                                   const float* scale_zp,
                                   size_t group_size) {
    for (size_t group_id = 0; group_id < S / group_size; group_id++) {
        const auto group_scale = static_cast<float16_t>(scale_zp[group_id * 2]);
        const auto group_zp = static_cast<float16_t>(scale_zp[group_id * 2 + 1]);
        const size_t offset = group_id * group_size;
        size_t i = 0;
#        if defined(HAVE_SVE) || defined(HAVE_NEON_FP16)
        // weight * group_scale per row, rounded in hardware; memcpy reads the ov::float16 bits without type punning.
        float16_t weighed_group_scale[R]{};
        for (size_t r = 0; r < R; r++) {
            float16_t w{};
            std::memcpy(&w, weight + r, sizeof(w));
            weighed_group_scale[r] = static_cast<float16_t>(static_cast<float>(w) * static_cast<float>(group_scale));
        }
#        endif
#        if defined(HAVE_SVE)
        const svbool_t pg_b08 = svptrue_b8();
        const svfloat16_t v_group_zp = svdup_n_f16(group_zp);
        for (; i + svcntb() <= group_size; i += svcntb()) {
            const svuint8_t v_u8 = svld1_u8(pg_b08, v + offset + i);
            const svfloat16_t v_f16_lo = svsub_f16_x(pg_b08, svcvt_f16_u16_x(pg_b08, svunpklo_u16(v_u8)), v_group_zp);
            const svfloat16_t v_f16_hi = svsub_f16_x(pg_b08, svcvt_f16_u16_x(pg_b08, svunpkhi_u16(v_u8)), v_group_zp);
            for (size_t r = 0; r < R; r++) {
                // SVE vectors are sizeless and cannot be array elements, so the scale is broadcast per row.
                const svfloat16_t v_scale = svdup_n_f16(weighed_group_scale[r]);
                auto* dst = reinterpret_cast<float16_t*>(out[r]) + offset + i;
                const svfloat16_t v_out_lo = svld1_f16(pg_b08, dst);
                const svfloat16_t v_out_hi = svld1_f16(pg_b08, dst + svcnth());
                svst1_f16(pg_b08, dst, svadd_f16_x(pg_b08, v_out_lo, svmul_f16_x(pg_b08, v_f16_lo, v_scale)));
                svst1_f16(pg_b08,
                          dst + svcnth(),
                          svadd_f16_x(pg_b08, v_out_hi, svmul_f16_x(pg_b08, v_f16_hi, v_scale)));
            }
        }
#        elif defined(HAVE_NEON_FP16)
        const float16x8_t v_group_zp = vdupq_n_f16(group_zp);
        float16x8_t v_weighed_group_scale[R];
        for (size_t r = 0; r < R; r++) {
            v_weighed_group_scale[r] = vdupq_n_f16(weighed_group_scale[r]);
        }
        for (; i + 16 <= group_size; i += 16) {
            const uint8x16_t v_u8 = vld1q_u8(v + offset + i);
            const float16x8_t v_f16_lo = vsubq_f16(vcvtq_f16_u16(vmovl_u8(vget_low_u8(v_u8))), v_group_zp);
            const float16x8_t v_f16_hi = vsubq_f16(vcvtq_f16_u16(vmovl_u8(vget_high_u8(v_u8))), v_group_zp);
            for (size_t r = 0; r < R; r++) {
                auto* dst = reinterpret_cast<float16_t*>(out[r]) + offset + i;
                vst1q_f16(dst, vaddq_f16(vld1q_f16(dst), vmulq_f16(v_f16_lo, v_weighed_group_scale[r])));
                vst1q_f16(dst + 8, vaddq_f16(vld1q_f16(dst + 8), vmulq_f16(v_f16_hi, v_weighed_group_scale[r])));
            }
        }
#        endif
        for (size_t r = 0; r < R; r++) {
            for (size_t j = i; j < group_size; j++) {
                out[r][offset + j] += weight[r] * (static_cast<float>(v[offset + j]) - group_zp) * group_scale;
            }
        }
    }
}
#    endif

// Calls f(std::integral_constant<size_t, R>{}, m) for consecutive tiles [m, m + R) of R <= 4 of the rows = q_len x G
// (token, head) rows, token-major (row m is query token m / G, head m % G in the group, G = h_each_group_len); a tile
// may span query tokens.
template <typename F>
static void for_each_row_tile(size_t rows, const F& f) {
    size_t m = 0;
    for (; m + 4 <= rows; m += 4) {
        f(std::integral_constant<size_t, 4>{}, m);
    }
    switch (rows - m) {
    case 3:
        f(std::integral_constant<size_t, 3>{}, m);
        break;
    case 2:
        f(std::integral_constant<size_t, 2>{}, m);
        break;
    case 1:
        f(std::integral_constant<size_t, 1>{}, m);
        break;
    default:
        break;
    }
}
#endif

template <typename T, typename T2, typename T3, typename TV = T2>
static void mha_single_token_kernel(const ov::intel_cpu::PlainTensor& query,
                                    const ov::intel_cpu::PlainTensor& present_key,
                                    const ov::intel_cpu::PlainTensor& present_value,
                                    const ov::intel_cpu::PlainTensor& alibi_mask,
                                    const ov::intel_cpu::PlainTensor& attention_mask,
                                    const ov::intel_cpu::PlainTensor& beams,
                                    ov::intel_cpu::PlainTensor& output_emb,
                                    ov::intel_cpu::PlainTensor& buf_attn_w,
                                    ov::intel_cpu::PlainTensor& buf_attn_score,
                                    bool has_out_transpose,
                                    bool auto_causal,
                                    float d_scale,
                                    const ov::intel_cpu::PlainTensor& past_k_scale_zp,
                                    const ov::intel_cpu::PlainTensor& past_v_scale_zp,
                                    ov::intel_cpu::PlainTensor& head_sum,
                                    size_t key_group_size,
                                    size_t value_group_size,
                                    bool quant_key_by_channel,
                                    const ov::intel_cpu::PlainTensor& sink_input,
                                    const ov::intel_cpu::CpuParallelPtr& cpu_parallel) {
    ov::intel_cpu::PlainTensor causal_mask;
    bool select_nfltmax_at_0 = false;
    auto B = query.size(0);
    auto H = query.size(1);
    auto q_len = query.size(2);
    auto S = query.size(3);
    auto SV = present_value.size(3);
    auto h_group_num = present_value.size(1);
    auto precision = ov::element::f32;
    if (std::is_same_v<T3, ov::float16>) {
        precision = ov::element::f16;
    }
    size_t h_each_group_len = 1;
    if (h_group_num != H) {
        h_each_group_len = H / h_group_num;
    }
    if (d_scale == 0.0F) {
        d_scale = 1.0F / sqrtf(static_cast<float>(S));
    }
    auto nthr = parallel_get_max_threads();
    auto kv_len = present_key.size(2);
    bool pastkv_is_int8 = static_cast<bool>(past_k_scale_zp);
#if defined(HAVE_AVX2) && !defined(HAVE_AVX512F)
    // avx2 will pre-compute the zero point and try to save the sub instruction in the dot_product,
    //  but it seems not necessary for avx512. Possible reason may be that for avx2 the cost of dot_product
    //  is larger than the memory access time, but for avx512 is not and the cost of pre-compute is a pure increase.
    if (pastkv_is_int8 && !quant_key_by_channel) {
        // be sure no false sharing
        size_t group_num = S / key_group_size;
        head_sum.resize<float>({B, H, q_len, group_num + 16});
        cpu_parallel->parallel_for3d(B, H, q_len, [&](size_t b, size_t h, size_t pq) {
            sum_q_head(query.ptr<T>(b, h, pq), S, key_group_size, head_sum.ptr<float>(b, h, pq));
        });
    }
#endif

#if defined(OPENVINO_ARCH_ARM64)
    // dot_product_u8_rows reads f32 query rows, so grouped key scoring converts other query types once here, into
    // buf_attn_score, instead of once per key row; with f16 kernels it thus replaces dot_product_fp16's f16 products
    // by f32 ones. query_f32 aliases buf_attn_score, which the value phase resizes and clears: it is valid only in
    // the key phase, and the buffer keeps the larger of the two sizes.
    const bool group_heads = std::is_same_v<T2, uint8_t> && !quant_key_by_channel && h_each_group_len > 1;
    if constexpr (!std::is_same_v<T, float>) {
        if (group_heads) {
            buf_attn_score.resize<float>({B, H, q_len, S});
            cpu_parallel->parallel_for3d(B, H, q_len, [&](size_t b, size_t h, size_t pq) {
                cvt_copy(buf_attn_score.ptr<float>(b, h, pq), query.ptr<T>(b, h, pq), S);
            });
        }
    }
#endif

    parallel_nt_static(nthr, [&](const size_t ithr, const size_t nthr) {
        size_t start{0};
        size_t end{0};
        splitter(B * h_group_num * kv_len, nthr, ithr, start, end);

        size_t b = 0;
        size_t h_group = 0;
        size_t pk = 0;
        if (start < end) {
            parallel_it_init(start, pk, kv_len, b, B, h_group, h_group_num);
            if (intel_cpu::all_of(1U, q_len, h_each_group_len)) {
                if (B == 1) {
                    // the memory will be continuous when b==1
                    for (size_t iwork = start; iwork < end; ++iwork) {
                        auto* p = past_k_scale_zp.ptr<float>(pk, 0, h_group);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        if (std::is_same_v<T3, ov::float16> && std::is_same_v<T, ov::float16>) {
                            if constexpr (std::is_same_v<T2, uint8_t>) {
                                auto p_k = present_key.ptr<T2>(0, h_group, pk);
                                prefetch_bytes(S, _MM_HINT_T0, 4096, p_k);
                                auto _qk = dot_product_fp16<ov::element::u8>(query.ptr<ov::float16>(0, h_group),
                                                                             p_k,
                                                                             S,
                                                                             p,
                                                                             p + 1,
                                                                             head_sum.ptr<float>(0, h_group),
                                                                             key_group_size);
                                buf_attn_w.ptr<T3>(0, h_group, 0)[pk] = _qk;
                                parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                                continue;
                            } else if constexpr (std::is_same_v<T2, ov::float16>) {
                                auto p_k = present_key.ptr<T2>(0, h_group, pk);
                                prefetch_bytes(S, _MM_HINT_T0, 4096, p_k);
                                auto _qk = dot_product_fp16<ov::element::f16>(query.ptr<ov::float16>(0, h_group),
                                                                              p_k,
                                                                              S,
                                                                              p,
                                                                              p + 1,
                                                                              head_sum.ptr<float>(0, h_group),
                                                                              key_group_size);
                                buf_attn_w.ptr<T3>(0, h_group, 0)[pk] = _qk;
                                parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                                continue;
                            }
                        }
#endif
                        if (quant_key_by_channel && pastkv_is_int8) {
                            auto* p_scale = past_k_scale_zp.ptr<float>(pk / key_group_size * 2, 0, h_group);
                            auto* p_zp = past_k_scale_zp.ptr<float>(pk / key_group_size * 2 + 1, 0, h_group);
                            auto* p_k = present_key.ptr<uint8_t>(0, h_group, pk);
                            prefetch_bytes(S, _MM_HINT_T0, 4096, p_k);
                            buf_attn_w.ptr<T3>(0, h_group, 0)[pk] =
                                dot_product_by_channel(query.ptr<T>(0, h_group), p_k, S, p_scale, p_zp, key_group_size);
                        } else {
                            auto p_k = present_key.ptr<T2>(0, h_group, pk);
                            prefetch_bytes(S, _MM_HINT_T0, 4096, p_k);
                            buf_attn_w.ptr<T3>(0, h_group, 0)[pk] = dot_product(query.ptr<T>(0, h_group),
                                                                                p_k,
                                                                                S,
                                                                                p,
                                                                                p + 1,
                                                                                head_sum.ptr<float>(0, h_group),
                                                                                key_group_size);
                        }
                        parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                    }
                } else {
                    for (size_t iwork = start; iwork < end; ++iwork) {
                        auto b_kv = beams ? beams.ptr<int32_t>(b)[pk] : b;
                        auto* p = past_k_scale_zp.ptr<float>(pk, b_kv, h_group);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                        if (std::is_same_v<T3, ov::float16> && std::is_same_v<T, ov::float16>) {
                            if constexpr (std::is_same_v<T2, uint8_t>) {
                                auto _qk = dot_product_fp16<ov::element::u8>(query.ptr<ov::float16>(b, h_group),
                                                                             present_key.ptr<T2>(b_kv, h_group, pk),
                                                                             S,
                                                                             p,
                                                                             p + 1,
                                                                             head_sum.ptr<float>(b, h_group),
                                                                             key_group_size);
                                buf_attn_w.ptr<T3>(b, h_group, 0)[pk] = _qk;
                                parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                                continue;
                            } else if constexpr (std::is_same_v<T2, ov::float16>) {
                                auto _qk = dot_product_fp16<ov::element::f16>(query.ptr<ov::float16>(b, h_group),
                                                                              present_key.ptr<T2>(b_kv, h_group, pk),
                                                                              S,
                                                                              p,
                                                                              p + 1,
                                                                              head_sum.ptr<float>(b, h_group),
                                                                              key_group_size);
                                buf_attn_w.ptr<T3>(b, h_group, 0)[pk] = _qk;
                                parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                                continue;
                            }
                        }
#endif
                        if (quant_key_by_channel && pastkv_is_int8) {
                            auto* p_scale = past_k_scale_zp.ptr<float>(pk / key_group_size * 2, b_kv, h_group);
                            auto* p_zp = past_k_scale_zp.ptr<float>(pk / key_group_size * 2 + 1, b_kv, h_group);
                            auto* p_k = present_key.ptr<uint8_t>(b_kv, h_group, pk);
                            buf_attn_w.ptr<T3>(b, h_group, 0)[pk] =
                                dot_product_by_channel(query.ptr<T>(b, h_group), p_k, S, p_scale, p_zp, key_group_size);
                        } else {
                            auto p_k = present_key.ptr<T2>(b_kv, h_group, pk);
                            buf_attn_w.ptr<T3>(b, h_group, 0)[pk] = dot_product(query.ptr<T>(b, h_group),
                                                                                p_k,
                                                                                S,
                                                                                p,
                                                                                p + 1,
                                                                                head_sum.ptr<float>(b, h_group),
                                                                                key_group_size);
                        }
                        parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                    }
                }
            } else {
#if defined(OPENVINO_ARCH_ARM64)
                if constexpr (std::is_same_v<T2, uint8_t>) {
                    if (group_heads) {
                        const ov::intel_cpu::PlainTensor& query_f32 = std::is_same_v<T, float> ? query : buf_attn_score;
                        for (size_t iwork = start; iwork < end; ++iwork) {
                            auto b_kv = beams ? beams.ptr<int32_t>(b)[pk] : b;
                            const auto* p = past_k_scale_zp.ptr<float>(pk, b_kv, h_group);
                            const auto* k = present_key.ptr<uint8_t>(b_kv, h_group, pk);
                            const size_t h0 = h_group * h_each_group_len;
                            for_each_row_tile(q_len * h_each_group_len, [&](auto tile, size_t m) {
                                constexpr size_t R = decltype(tile)::value;
                                std::array<const float*, R> q_rows{};
                                std::array<T3*, R> dst_rows{};
                                for (size_t r = 0; r < R; r++) {
                                    const size_t pq = (m + r) / h_each_group_len;
                                    const size_t h = h0 + (m + r) % h_each_group_len;
                                    q_rows[r] = query_f32.ptr<float>(b, h, pq);
                                    dst_rows[r] = buf_attn_w.ptr<T3>(b, h, pq) + pk;
                                }
                                std::array<float, R> qk{};
                                dot_product_u8_rows<R>(q_rows.data(), k, S, p, key_group_size, qk.data());
                                for (size_t r = 0; r < R; r++) {
                                    T3* dst = dst_rows[r];
#    if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                                    if constexpr (std::is_same_v<T3, ov::float16>) {
                                        // Hardware rounding, not the out-of-line ov::float16 constructor (they differ
                                        // only for f16 subnormals, #38797). float16_t takes this file's usual guard,
                                        // and memcpy stores its bits into ov::float16 without type punning (the
                                        // void* cast keeps GCC's -Wclass-memaccess quiet).
                                        const auto qk_f16 = static_cast<float16_t>(qk[r]);
                                        std::memcpy(static_cast<void*>(dst), &qk_f16, sizeof(qk_f16));
                                        continue;
                                    }
#    endif
                                    *dst = static_cast<T3>(qk[r]);
                                }
                            });
                            parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                        }
                        return;
                    }
                }
#endif
                for (size_t iwork = start; iwork < end; ++iwork) {
                    auto b_kv = beams ? beams.ptr<int32_t>(b)[pk] : b;
                    for (size_t pq = 0; pq < q_len; pq++) {
                        auto* p = past_k_scale_zp.ptr<float>(pk, b_kv, h_group);
                        for (size_t h = h_group * h_each_group_len; h < (h_group + 1) * h_each_group_len; h++) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                            if (std::is_same_v<T3, ov::float16> && std::is_same_v<T, ov::float16>) {
                                if constexpr (std::is_same_v<T2, uint8_t>) {
                                    auto _qk = dot_product_fp16<ov::element::u8>(query.ptr<ov::float16>(b, h, pq),
                                                                                 present_key.ptr<T2>(b_kv, h_group, pk),
                                                                                 S,
                                                                                 p,
                                                                                 p + 1,
                                                                                 head_sum.ptr<float>(b, h, pq),
                                                                                 key_group_size);
                                    buf_attn_w.ptr<T3>(b, h, pq)[pk] = _qk;
                                    continue;
                                } else if constexpr (std::is_same_v<T2, ov::float16>) {
                                    auto _qk =
                                        dot_product_fp16<ov::element::f16>(query.ptr<ov::float16>(b, h, pq),
                                                                           present_key.ptr<T2>(b_kv, h_group, pk),
                                                                           S,
                                                                           p,
                                                                           p + 1,
                                                                           head_sum.ptr<float>(b, h, pq),
                                                                           key_group_size);
                                    buf_attn_w.ptr<T3>(b, h, pq)[pk] = _qk;
                                    continue;
                                }
                            }
#endif
                            if (quant_key_by_channel && pastkv_is_int8) {
                                auto* p_scale = past_k_scale_zp.ptr<float>(pk / key_group_size * 2, b_kv, h_group);
                                auto* p_zp = past_k_scale_zp.ptr<float>(pk / key_group_size * 2 + 1, b_kv, h_group);
                                auto* p_k = present_key.ptr<uint8_t>(b_kv, h_group, pk);
                                buf_attn_w.ptr<T3>(b, h, pq)[pk] = dot_product_by_channel(query.ptr<T>(b, h, pq),
                                                                                          p_k,
                                                                                          S,
                                                                                          p_scale,
                                                                                          p_zp,
                                                                                          key_group_size);
                            } else {
                                buf_attn_w.ptr<T3>(b, h, pq)[pk] = dot_product(query.ptr<T>(b, h, pq),
                                                                               present_key.ptr<T2>(b_kv, h_group, pk),
                                                                               S,
                                                                               p,
                                                                               p + 1,
                                                                               head_sum.ptr<float>(b, h, pq),
                                                                               key_group_size);
                            }
                        }
                    }
                    parallel_it_step(pk, kv_len, b, B, h_group, h_group_num);
                }
            }
        }
    });

    cpu_parallel->parallel_for3d(B, H, q_len, [&](size_t b, size_t h, size_t pq) {
        auto cur_kv_len = kv_len;
        auto ncausal = auto_causal ? (cur_kv_len - q_len + pq + 1) : cur_kv_len;
        // apply attention mask & sofmax
        T3* alibi_ptr = alibi_mask ? &alibi_mask.at<T3>({b, h, pq, 0}, true) : nullptr;
        uint8_t* attn_mask_ptr = nullptr;
        auto attn_mask_prec = attention_mask.get_precision();
        if (attention_mask) {
            attn_mask_ptr = reinterpret_cast<uint8_t*>(&attention_mask.at<T>({b, h, pq, 0}, true));
        }
        uint8_t* cmask_ptr = causal_mask ? &causal_mask.at<uint8_t>({b, h, pq, 0}, true) : nullptr;
        float* sink = nullptr;
        if (sink_input) {
            sink = &sink_input.at<float>({b, h, pq, 0}, true);
        }
        attn_softmax_kernel<T3>(buf_attn_w.ptr<T3>(b, h, pq),
                                buf_attn_w.ptr<T3>(b, h, pq),
                                d_scale,
                                alibi_ptr,
                                attn_mask_ptr,
                                cmask_ptr,
                                select_nfltmax_at_0,
                                ncausal,
                                cur_kv_len,
                                attn_mask_prec,
                                precision,
                                sink);
    });

    // attn_w * V
    // Fast Path if there are enough works for each thread
    if (B >= static_cast<size_t>(nthr)) {
        buf_attn_score.resize<T3>({static_cast<size_t>(nthr), q_len, h_each_group_len, SV});
        cpu_parallel->parallel_for2d(B, h_group_num, [&](size_t b, size_t h_group) {
            auto ithr = parallel_get_thread_num();
            memset(buf_attn_score.ptr<T3>(ithr), 0, q_len * h_each_group_len * SV * sizeof(T3));
            for (size_t pv = 0; pv < kv_len; pv++) {
                auto b_kv = beams ? beams.ptr<int32_t>(b)[pv] : b;
                auto* v = present_value.ptr<TV>(b_kv, h_group, pv);
                auto* p = past_v_scale_zp.ptr<float>(pv, b_kv, h_group);
#if defined(OPENVINO_ARCH_ARM64)
                // Values are quantized per token whatever quant_key_by_channel, so both value paths group heads on
                // h_each_group_len alone, unlike group_heads.
                if constexpr (std::is_same_v<TV, uint8_t>) {
                    if (h_each_group_len > 1) {
                        const size_t h0 = h_group * h_each_group_len;
                        for_each_row_tile(q_len * h_each_group_len, [&](auto tile, size_t m) {
                            constexpr size_t R = decltype(tile)::value;
                            std::array<T3*, R> out{};
                            std::array<T3, R> w{};
                            for (size_t r = 0; r < R; r++) {
                                const size_t pq = (m + r) / h_each_group_len;
                                const size_t g = (m + r) % h_each_group_len;
                                out[r] = buf_attn_score.ptr<T3>(ithr, pq, g);
                                w[r] = buf_attn_w.ptr<T3>(b, h0 + g, pq)[pv];
                            }
                            attn_acc_value_u8_rows<R>(out.data(), w.data(), v, SV, p, value_group_size);
                        });
                        continue;
                    }
                }
#endif
                for (size_t pq = 0; pq < q_len; pq++) {
                    for (size_t h = h_group * h_each_group_len, group_idx = 0; h < (h_group + 1) * h_each_group_len;
                         h++, group_idx++) {
                        attn_acc_value(buf_attn_score.ptr<T3>(ithr, pq, group_idx),
                                       buf_attn_w.ptr<T3>(b, h, pq)[pv],
                                       v,
                                       SV,
                                       p + 0,
                                       p + 1,
                                       value_group_size);
                    }
                }
            }
            // convert to dst
            for (size_t pq = 0; pq < q_len; pq++) {
                for (size_t h = h_group * h_each_group_len, group_idx = 0; h < (h_group + 1) * h_each_group_len;
                     h++, group_idx++) {
                    auto* dst = has_out_transpose ? output_emb.ptr<T>(b, pq, h * SV) : output_emb.ptr<T>(b, h, pq);
                    cvt_copy(dst, buf_attn_score.ptr<T3>(ithr, pq, group_idx), SV);
                }
            }
        });
        return;
    }

    buf_attn_score.resize<T3>({static_cast<size_t>(nthr), B, q_len, H, SV});
    // buf_attn_w {B, H, q_len, kv_len}
    parallel_nt_static(nthr, [&](const size_t ithr, const size_t nthr) {
        size_t start{0};
        size_t end{0};
        splitter(B * h_group_num * kv_len, nthr, ithr, start, end);

        memset(buf_attn_score.ptr<T3>(ithr, 0, 0, 0, 0), 0, buf_attn_score.stride(0) * sizeof(T3));

        size_t b = 0;
        size_t h_group = 0;
        size_t pv = 0;
        if (start < end) {
            parallel_it_init(start, pv, kv_len, b, B, h_group, h_group_num);
            if (intel_cpu::all_of(1U, q_len, h_each_group_len)) {
                for (size_t iwork = start; iwork < end; ++iwork) {
                    auto b_kv = beams ? beams.ptr<int32_t>(b)[pv] : b;
                    auto* v = present_value.ptr<TV>(b_kv, h_group, pv);
                    auto* p = past_v_scale_zp.ptr<float>(pv, b_kv, h_group);
                    attn_acc_value(buf_attn_score.ptr<T3>(ithr, b, 0, h_group),
                                   buf_attn_w.ptr<T3>(b, h_group, 0, pv)[0],
                                   v,
                                   SV,
                                   p + 0,
                                   p + 1,
                                   value_group_size);
                    parallel_it_step(pv, kv_len, b, B, h_group, h_group_num);
                }
            } else {
                for (size_t iwork = start; iwork < end; ++iwork) {
                    auto b_kv = beams ? beams.ptr<int32_t>(b)[pv] : b;
                    auto* v = present_value.ptr<TV>(b_kv, h_group, pv);
                    auto* p = past_v_scale_zp.ptr<float>(pv, b_kv, h_group);
#if defined(OPENVINO_ARCH_ARM64)
                    if constexpr (std::is_same_v<TV, uint8_t>) {
                        if (h_each_group_len > 1) {
                            const size_t h0 = h_group * h_each_group_len;
                            for_each_row_tile(q_len * h_each_group_len, [&](auto tile, size_t m) {
                                constexpr size_t R = decltype(tile)::value;
                                std::array<T3*, R> out{};
                                std::array<T3, R> w{};
                                for (size_t r = 0; r < R; r++) {
                                    const size_t pq = (m + r) / h_each_group_len;
                                    const size_t g = (m + r) % h_each_group_len;
                                    out[r] = buf_attn_score.ptr<T3>(ithr, b, pq, h0 + g);
                                    w[r] = buf_attn_w.ptr<T3>(b, h0 + g, pq)[pv];
                                }
                                attn_acc_value_u8_rows<R>(out.data(), w.data(), v, SV, p, value_group_size);
                            });
                            parallel_it_step(pv, kv_len, b, B, h_group, h_group_num);
                            continue;
                        }
                    }
#endif
                    for (size_t pq = 0; pq < q_len; pq++) {
                        for (size_t h = h_group * h_each_group_len; h < (h_group + 1) * h_each_group_len; h++) {
                            attn_acc_value(buf_attn_score.ptr<T3>(ithr, b, pq, h),
                                           buf_attn_w.ptr<T3>(b, h, pq)[pv],
                                           v,
                                           SV,
                                           p + 0,
                                           p + 1,
                                           value_group_size);
                        }
                    }
                    parallel_it_step(pv, kv_len, b, B, h_group, h_group_num);
                }
            }
        }
    });

    auto bhl_loop = [&](size_t b, size_t h, size_t pq) {
        auto* temp = buf_attn_score.ptr<T3>(0, b, pq, h);
        size_t temp_stride = buf_attn_score.stride(0);
        auto* dst = has_out_transpose ? output_emb.ptr<T>(b, pq, h * SV) : output_emb.ptr<T>(b, h, pq);
        attn_reduce(dst, temp, nthr, SV, temp_stride);
    };

    parallel_nt_static(nthr, [&](const int ithr, const int nthr) {
        for_3d(ithr, nthr, B, H, q_len, bhl_loop);
    });
}

// Mixed key/value cache dispatch on the query precision, through OV_SWITCH so that selective builds can drop the
// specializations they don't use.
template <typename F>
struct MhaMixedCacheContext {
    const F& run;
    bool executed = false;
};

template <typename T>
struct MhaMixedCacheExecute {
    template <typename F>
    void operator()(MhaMixedCacheContext<F>& ctx) const {
        ctx.run(T{});
        ctx.executed = true;
    }
};

void mha_single_token(const ov::intel_cpu::PlainTensor& query,
                      const ov::intel_cpu::PlainTensor& present_key,
                      const ov::intel_cpu::PlainTensor& present_value,
                      const ov::intel_cpu::PlainTensor& alibi_mask,
                      const ov::intel_cpu::PlainTensor& attention_mask,
                      const ov::intel_cpu::PlainTensor& beams,
                      ov::intel_cpu::PlainTensor& output_emb,
                      ov::intel_cpu::PlainTensor& buf_attn_w,
                      ov::intel_cpu::PlainTensor& buf_attn_score,
                      bool has_out_transpose,
                      bool auto_causal,
                      float d_scale,
                      const ov::intel_cpu::PlainTensor& past_k_scale_zp,
                      const ov::intel_cpu::PlainTensor& past_v_scale_zp,
                      ov::intel_cpu::PlainTensor& head_sum,
                      size_t key_group_size,
                      size_t value_group_size,
                      bool quant_key_by_channel,
                      const ov::intel_cpu::PlainTensor& sink_input,
                      const ov::intel_cpu::CpuParallelPtr& cpu_parallel) {
    // KEY_CACHE_PRECISION and VALUE_CACHE_PRECISION may differ, e.g. a u8 key cache with an f16 value cache.
    // The dispatch further down only looks at the key cache, so handle that case here: one of the caches is u8
    // and the other one has the query precision.
    if (present_key.get_precision() != present_value.get_precision()) {
        const bool u8_key = present_key.get_precision() == ov::element::u8;
        OPENVINO_ASSERT(present_key.get_precision() == (u8_key ? ov::element::u8 : query.get_precision()) &&
                            present_value.get_precision() == (u8_key ? query.get_precision() : ov::element::u8),
                        "Unsupported key/value cache precisions: ",
                        present_key.get_precision(),
                        "/",
                        present_value.get_precision());
        auto run = [&](auto q_type) {
            using T = decltype(q_type);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
            using T3 = std::conditional_t<std::is_same_v<T, ov::float16>, ov::float16, float>;
            if constexpr (std::is_same_v<T, ov::float16>) {
                OPENVINO_ASSERT(!(u8_key && quant_key_by_channel),
                                "Unsupported precision: u8 key cache quantized by channel");
            }
#else
            using T3 = float;
#endif
            if (u8_key) {
                mha_single_token_kernel<T, uint8_t, T3, T>(query,
                                                           present_key,
                                                           present_value,
                                                           alibi_mask,
                                                           attention_mask,
                                                           beams,
                                                           output_emb,
                                                           buf_attn_w,
                                                           buf_attn_score,
                                                           has_out_transpose,
                                                           auto_causal,
                                                           d_scale,
                                                           past_k_scale_zp,
                                                           past_v_scale_zp,
                                                           head_sum,
                                                           key_group_size,
                                                           value_group_size,
                                                           quant_key_by_channel,
                                                           sink_input,
                                                           cpu_parallel);
            } else {
                mha_single_token_kernel<T, T, T3, uint8_t>(query,
                                                           present_key,
                                                           present_value,
                                                           alibi_mask,
                                                           attention_mask,
                                                           beams,
                                                           output_emb,
                                                           buf_attn_w,
                                                           buf_attn_score,
                                                           has_out_transpose,
                                                           auto_causal,
                                                           d_scale,
                                                           past_k_scale_zp,
                                                           past_v_scale_zp,
                                                           head_sum,
                                                           key_group_size,
                                                           value_group_size,
                                                           quant_key_by_channel,
                                                           sink_input,
                                                           cpu_parallel);
            }
        };
        MhaMixedCacheContext<decltype(run)> ctx{run};
        {
            // SELECTIVE_BUILD_ANALYZER builds: OV_SWITCH pastes SWITCH_intel_cpu, declared only in ov::intel_cpu.
            using namespace ov::intel_cpu;
#if defined(OPENVINO_ARCH_ARM64)
            OV_SWITCH(intel_cpu,
                      MhaMixedCacheExecute,
                      ctx,
                      query.get_precision(),
                      OV_CASE(ov::element::f32, float),
                      OV_CASE(ov::element::f16, ov::float16))
#else
            OV_SWITCH(intel_cpu,
                      MhaMixedCacheExecute,
                      ctx,
                      query.get_precision(),
                      OV_CASE(ov::element::f32, float),
                      OV_CASE(ov::element::f16, ov::float16),
                      OV_CASE(ov::element::bf16, ov::bfloat16))
#endif
        }
        OPENVINO_ASSERT(ctx.executed, "Unsupported precision: ", query.get_precision());
        return;
    }

#if !defined(OPENVINO_ARCH_ARM64)
    if (query.get_precision() == ov::element::bf16) {
        if (present_key.get_precision() == ov::element::u8) {
            mha_single_token_kernel<ov::bfloat16, uint8_t, float>(query,
                                                                  present_key,
                                                                  present_value,
                                                                  alibi_mask,
                                                                  attention_mask,
                                                                  beams,
                                                                  output_emb,
                                                                  buf_attn_w,
                                                                  buf_attn_score,
                                                                  has_out_transpose,
                                                                  auto_causal,
                                                                  d_scale,
                                                                  past_k_scale_zp,
                                                                  past_v_scale_zp,
                                                                  head_sum,
                                                                  key_group_size,
                                                                  value_group_size,
                                                                  quant_key_by_channel,
                                                                  sink_input,
                                                                  cpu_parallel);
        } else {
            mha_single_token_kernel<ov::bfloat16, ov::bfloat16, float>(query,
                                                                       present_key,
                                                                       present_value,
                                                                       alibi_mask,
                                                                       attention_mask,
                                                                       beams,
                                                                       output_emb,
                                                                       buf_attn_w,
                                                                       buf_attn_score,
                                                                       has_out_transpose,
                                                                       auto_causal,
                                                                       d_scale,
                                                                       past_k_scale_zp,
                                                                       past_v_scale_zp,
                                                                       head_sum,
                                                                       key_group_size,
                                                                       value_group_size,
                                                                       quant_key_by_channel,
                                                                       sink_input,
                                                                       cpu_parallel);
        }
    } else
#endif
        if (query.get_precision() == ov::element::f16) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (present_key.get_precision() == ov::element::f16) {
            mha_single_token_kernel<ov::float16, ov::float16, ov::float16>(query,
                                                                           present_key,
                                                                           present_value,
                                                                           alibi_mask,
                                                                           attention_mask,
                                                                           beams,
                                                                           output_emb,
                                                                           buf_attn_w,
                                                                           buf_attn_score,
                                                                           has_out_transpose,
                                                                           auto_causal,
                                                                           d_scale,
                                                                           past_k_scale_zp,
                                                                           past_v_scale_zp,
                                                                           head_sum,
                                                                           key_group_size,
                                                                           value_group_size,
                                                                           quant_key_by_channel,
                                                                           sink_input,
                                                                           cpu_parallel);
        } else if (present_key.get_precision() == ov::element::u8 && !quant_key_by_channel) {
            mha_single_token_kernel<ov::float16, uint8_t, ov::float16>(query,
                                                                       present_key,
                                                                       present_value,
                                                                       alibi_mask,
                                                                       attention_mask,
                                                                       beams,
                                                                       output_emb,
                                                                       buf_attn_w,
                                                                       buf_attn_score,
                                                                       has_out_transpose,
                                                                       auto_causal,
                                                                       d_scale,
                                                                       past_k_scale_zp,
                                                                       past_v_scale_zp,
                                                                       head_sum,
                                                                       key_group_size,
                                                                       value_group_size,
                                                                       quant_key_by_channel,
                                                                       sink_input,
                                                                       cpu_parallel);

        } else {
            OPENVINO_THROW("Unsupported precision: ", present_key.get_precision());
        }
#else
        if (present_key.get_precision() == ov::element::u8) {
            mha_single_token_kernel<ov::float16, uint8_t, float>(query,
                                                                 present_key,
                                                                 present_value,
                                                                 alibi_mask,
                                                                 attention_mask,
                                                                 beams,
                                                                 output_emb,
                                                                 buf_attn_w,
                                                                 buf_attn_score,
                                                                 has_out_transpose,
                                                                 auto_causal,
                                                                 d_scale,
                                                                 past_k_scale_zp,
                                                                 past_v_scale_zp,
                                                                 head_sum,
                                                                 key_group_size,
                                                                 value_group_size,
                                                                 quant_key_by_channel,
                                                                 sink_input,
                                                                 cpu_parallel);
        } else {
            mha_single_token_kernel<ov::float16, ov::float16, float>(query,
                                                                     present_key,
                                                                     present_value,
                                                                     alibi_mask,
                                                                     attention_mask,
                                                                     beams,
                                                                     output_emb,
                                                                     buf_attn_w,
                                                                     buf_attn_score,
                                                                     has_out_transpose,
                                                                     auto_causal,
                                                                     d_scale,
                                                                     past_k_scale_zp,
                                                                     past_v_scale_zp,
                                                                     head_sum,
                                                                     key_group_size,
                                                                     value_group_size,
                                                                     quant_key_by_channel,
                                                                     sink_input,
                                                                     cpu_parallel);
        }
#endif
    } else if (query.get_precision() == ov::element::f32) {
        if (present_key.get_precision() == ov::element::u8) {
            mha_single_token_kernel<float, uint8_t, float>(query,
                                                           present_key,
                                                           present_value,
                                                           alibi_mask,
                                                           attention_mask,
                                                           beams,
                                                           output_emb,
                                                           buf_attn_w,
                                                           buf_attn_score,
                                                           has_out_transpose,
                                                           auto_causal,
                                                           d_scale,
                                                           past_k_scale_zp,
                                                           past_v_scale_zp,
                                                           head_sum,
                                                           key_group_size,
                                                           value_group_size,
                                                           quant_key_by_channel,
                                                           sink_input,
                                                           cpu_parallel);
        } else if (present_key.get_precision() == ov::element::f16) {
            mha_single_token_kernel<float, ov::float16, float>(query,
                                                               present_key,
                                                               present_value,
                                                               alibi_mask,
                                                               attention_mask,
                                                               beams,
                                                               output_emb,
                                                               buf_attn_w,
                                                               buf_attn_score,
                                                               has_out_transpose,
                                                               auto_causal,
                                                               d_scale,
                                                               past_k_scale_zp,
                                                               past_v_scale_zp,
                                                               head_sum,
                                                               key_group_size,
                                                               value_group_size,
                                                               quant_key_by_channel,
                                                               sink_input,
                                                               cpu_parallel);
        } else {
            mha_single_token_kernel<float, float, float>(query,
                                                         present_key,
                                                         present_value,
                                                         alibi_mask,
                                                         attention_mask,
                                                         beams,
                                                         output_emb,
                                                         buf_attn_w,
                                                         buf_attn_score,
                                                         has_out_transpose,
                                                         auto_causal,
                                                         d_scale,
                                                         past_k_scale_zp,
                                                         past_v_scale_zp,
                                                         head_sum,
                                                         key_group_size,
                                                         value_group_size,
                                                         quant_key_by_channel,
                                                         sink_input,
                                                         cpu_parallel);
        }
    } else {
        OPENVINO_THROW("Unsupported precision: ", query.get_precision());
    }
}

}  // namespace ov::Extensions::Cpu::XARCH
