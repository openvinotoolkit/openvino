// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "paged_causal_conv1d.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "cpu_parallel.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/parallel.hpp"
#include "openvino/core/type/bfloat16.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/core/type/float16.hpp"
#include "scaled_attn/common.hpp"

#if defined(HAVE_AVX2)
#    include <immintrin.h>
#endif

namespace ov::Extensions::Cpu::XARCH {

namespace {

constexpr size_t kChannelBlock = 64;
#if defined(HAVE_AVX2)
// The optimized kernel handles 3 and 4 taps.
constexpr size_t kMaxFastTaps = 4;
#endif

// The part of conv_state_table that token t flushes the state to, or nullptr if it does not flush: a token flushes
// when it completes a cache interval or ends the sequence, and the sequence has a block for that slot.
template <typename StateType>
StateType* get_flush_dst(StateType* conv_state_table,
                         const int32_t* block_indices,
                         const int32_t blk_begin,
                         const int32_t block_span,
                         const int32_t prev_nums,
                         const int32_t seq_interval,
                         const int32_t t,
                         const int32_t seq_tokens,
                         const size_t state_stride,
                         const size_t state_off) {
    const int32_t cached_tokens = prev_nums + (t + 1);
    const bool interval_hit = (seq_interval > 0) && ((cached_tokens % seq_interval) == 0);
    const bool is_last_token = (t == seq_tokens - 1);
    if (!interval_hit && !is_last_token) {
        return nullptr;
    }
    const int32_t slot = (seq_interval > 0) ? (1 + (cached_tokens - 1) / seq_interval) : 1;
    if (slot >= block_span) {
        return nullptr;
    }
    return conv_state_table + static_cast<size_t>(block_indices[blk_begin + slot]) * state_stride + state_off;
}

// Flush state to conv_state_table when interval or last-token condition is met.
// Called from the inner token loop of both ref and optimized kernels.
template <typename StateType>
void maybe_flush_state(StateType* conv_state_table,
                       const float* local_state,
                       const int32_t* block_indices,
                       const int32_t blk_begin,
                       const int32_t block_span,
                       const int32_t prev_nums,
                       const int32_t seq_interval,
                       const int32_t t,
                       const int32_t seq_tokens,
                       const size_t state_stride,
                       const size_t state_off,
                       const size_t h_count,
                       const size_t window) {
    if (auto* dst = get_flush_dst(conv_state_table,
                                  block_indices,
                                  blk_begin,
                                  block_span,
                                  prev_nums,
                                  seq_interval,
                                  t,
                                  seq_tokens,
                                  state_stride,
                                  state_off)) {
        const size_t write_count = h_count * window;
        cvt_copy(dst,
                 local_state + state_off,
                 /*m=*/size_t{1},
                 /*n=*/write_count,
                 /*src_stride=*/write_count,
                 /*dst_stride=*/write_count);
    }
}

// Scalar conv1d computation for a channel range [h_begin, h_end).
// Shifts state (over the full causal window), inserts new token, computes dot product with
// weight (over num_taps taps spaced `dilation` apart within the window).
// DataT may be f32/bf16/f16 for token_ptr/conv_weight/conv_bias/out_ptr;
// local_state remains f32 to preserve accumulation precision.
template <typename DataT>
void conv1d_scalar(float* local_state,
                   const DataT* token_ptr,
                   const DataT* conv_weight,
                   const DataT* conv_bias,
                   const bool has_bias,
                   DataT* out_ptr,
                   const size_t h_begin,
                   const size_t h_end,
                   const size_t num_taps,
                   const size_t dilation,
                   const size_t window) {
    for (size_t h = h_begin; h < h_end; h++) {
        float* state_h = local_state + h * window;
        for (size_t k = 0; k + 1 < window; k++) {
            state_h[k] = state_h[k + 1];
        }
        state_h[window - 1] = static_cast<float>(token_ptr[h]);

        const DataT* weight_h = conv_weight + h * num_taps;
        float sum = has_bias ? static_cast<float>(conv_bias[h]) : 0.0F;
        for (size_t k = 0; k < num_taps; k++) {
            sum += state_h[k * dilation] * static_cast<float>(weight_h[k]);
        }
        out_ptr[h] = static_cast<DataT>(sum);
    }
}

template <typename DataT, typename StateType>
void paged_causal_conv1d_ref(const DataT* input_embeds,
                             StateType* conv_state_table,
                             const DataT* conv_weight,
                             const DataT* conv_bias,
                             const bool has_bias,
                             const int32_t* subsequence_begins,
                             const int32_t* block_indices,
                             const int32_t* block_indices_begins,
                             const int32_t* past_lens,
                             const int32_t* cache_interval,
                             DataT* output_embeds,
                             const size_t batch_size_in_tokens,
                             const size_t hidden_size,
                             const size_t num_taps,
                             const size_t dilation,
                             const size_t seq_count,
                             float* local_state,
                             const ov::intel_cpu::CpuParallelPtr& cpu_parallel) {
    const size_t window = (num_taps - 1) * dilation + 1;
    const size_t state_stride = hidden_size * window;
    const size_t block_count = (hidden_size + kChannelBlock - 1) / kChannelBlock;

    // Parallelize across (sequence, channel_block).
    cpu_parallel->parallel_for2d(seq_count, block_count, [&](size_t s, size_t blk) {
        const int32_t token_begin = subsequence_begins[s];
        const int32_t token_end = subsequence_begins[s + 1];
        OPENVINO_ASSERT(token_begin >= 0 && token_end >= token_begin,
                        "PagedCausalConv1D has invalid subsequence range [",
                        token_begin,
                        ", ",
                        token_end,
                        ") at sequence ",
                        s);
        OPENVINO_ASSERT(static_cast<size_t>(token_end) <= batch_size_in_tokens,
                        "PagedCausalConv1D has subsequence end out of bounds. token_end=",
                        token_end,
                        ", batch_size_in_tokens=",
                        batch_size_in_tokens);

        const int32_t blk_begin = block_indices_begins[s];
        const int32_t blk_end = block_indices_begins[s + 1];
        OPENVINO_ASSERT(blk_begin >= 0 && blk_end > blk_begin,
                        "PagedCausalConv1D expects at least one block per sequence, got [",
                        blk_begin,
                        ", ",
                        blk_end,
                        ") at sequence ",
                        s);

        const int32_t block_span = blk_end - blk_begin;
        OPENVINO_ASSERT(
            block_span > 1,
            "PagedCausalConv1D expects at least two logical blocks per sequence (read block 0, write block 1..N), got ",
            block_span,
            " at sequence ",
            s);

        const int32_t seq_interval = cache_interval[s];
        const int32_t prev_nums = (seq_interval > 0) ? (past_lens[s] % seq_interval) : 0;
        const int32_t seq_tokens = token_end - token_begin;

        const size_t h_begin = blk * kChannelBlock;
        const size_t h_end = std::min(h_begin + kChannelBlock, hidden_size);
        const size_t h_count = h_end - h_begin;
        const size_t state_off = h_begin * window;

        // Each worker thread owns a private [state_stride] row of local_state. Since different
        // (s, blk) pairs may land on the same thread, the row is reused across pairs but always
        // holds only the current task's data.
        const size_t tid = static_cast<size_t>(parallel_get_thread_num());
        float* thread_local_state = local_state + tid * state_stride;

        // Promote only the channel slice this task owns from the state table to f32.
        const int32_t read_physical_block = block_indices[blk_begin];
        cvt_copy(thread_local_state + state_off,
                 conv_state_table + static_cast<size_t>(read_physical_block) * state_stride + state_off,
                 /*m=*/size_t{1},
                 /*n=*/h_count * window,
                 /*src_stride=*/h_count * window,
                 /*dst_stride=*/h_count * window);

        for (int32_t t = 0; t < seq_tokens; t++) {
            const size_t token_idx = static_cast<size_t>(token_begin) + static_cast<size_t>(t);
            const auto* token_ptr = input_embeds + token_idx * hidden_size;
            auto* out_ptr = output_embeds + token_idx * hidden_size;

            conv1d_scalar(thread_local_state,
                          token_ptr,
                          conv_weight,
                          conv_bias,
                          has_bias,
                          out_ptr,
                          h_begin,
                          h_end,
                          num_taps,
                          dilation,
                          window);

            maybe_flush_state(conv_state_table,
                              thread_local_state,
                              block_indices,
                              blk_begin,
                              block_span,
                              prev_nums,
                              seq_interval,
                              t,
                              seq_tokens,
                              state_stride,
                              state_off,
                              h_count,
                              window);
        }
    });
}

template <typename DataT, typename StateType>
void paged_causal_conv1d_optimized(const DataT* input_embeds,
                                   StateType* conv_state_table,
                                   const DataT* conv_weight,
                                   const DataT* conv_bias,
                                   const bool has_bias,
                                   const int32_t* subsequence_begins,
                                   const int32_t* block_indices,
                                   const int32_t* block_indices_begins,
                                   const int32_t* past_lens,
                                   const int32_t* cache_interval,
                                   DataT* output_embeds,
                                   const size_t batch_size_in_tokens,
                                   const size_t hidden_size,
                                   const size_t num_taps,
                                   const size_t dilation,
                                   const size_t seq_count,
                                   float* local_state,
                                   const ov::intel_cpu::CpuParallelPtr& cpu_parallel) {
#if !defined(HAVE_AVX2)
    paged_causal_conv1d_ref(input_embeds,
                            conv_state_table,
                            conv_weight,
                            conv_bias,
                            has_bias,
                            subsequence_begins,
                            block_indices,
                            block_indices_begins,
                            past_lens,
                            cache_interval,
                            output_embeds,
                            batch_size_in_tokens,
                            hidden_size,
                            num_taps,
                            dilation,
                            seq_count,
                            local_state,
                            cpu_parallel);
#else
    if (num_taps != 3 && num_taps != kMaxFastTaps) {
        paged_causal_conv1d_ref(input_embeds,
                                conv_state_table,
                                conv_weight,
                                conv_bias,
                                has_bias,
                                subsequence_begins,
                                block_indices,
                                block_indices_begins,
                                past_lens,
                                cache_interval,
                                output_embeds,
                                batch_size_in_tokens,
                                hidden_size,
                                num_taps,
                                dilation,
                                seq_count,
                                local_state,
                                cpu_parallel);
        return;
    }

    const size_t window = (num_taps - 1) * dilation + 1;
    const size_t state_stride = hidden_size * window;
    const size_t block_count = (hidden_size + kChannelBlock - 1) / kChannelBlock;

    // Parallelize across (sequence, channel_block).
    cpu_parallel->parallel_for2d(seq_count, block_count, [&](size_t s, size_t blk) {
        const int32_t token_begin = subsequence_begins[s];
        const int32_t token_end = subsequence_begins[s + 1];
        OPENVINO_ASSERT(token_begin >= 0 && token_end >= token_begin,
                        "PagedCausalConv1D has invalid subsequence range [",
                        token_begin,
                        ", ",
                        token_end,
                        ") at sequence ",
                        s);
        OPENVINO_ASSERT(static_cast<size_t>(token_end) <= batch_size_in_tokens,
                        "PagedCausalConv1D has subsequence end out of bounds. token_end=",
                        token_end,
                        ", batch_size_in_tokens=",
                        batch_size_in_tokens);

        const int32_t blk_begin = block_indices_begins[s];
        const int32_t blk_end = block_indices_begins[s + 1];
        OPENVINO_ASSERT(blk_begin >= 0 && blk_end > blk_begin,
                        "PagedCausalConv1D expects at least one block per sequence, got [",
                        blk_begin,
                        ", ",
                        blk_end,
                        ") at sequence ",
                        s);

        const int32_t block_span = blk_end - blk_begin;
        OPENVINO_ASSERT(
            block_span > 1,
            "PagedCausalConv1D expects at least two logical blocks per sequence (read block 0, write block 1..N), got ",
            block_span,
            " at sequence ",
            s);

        const int32_t seq_interval = cache_interval[s];
        const int32_t prev_nums = (seq_interval > 0) ? (past_lens[s] % seq_interval) : 0;
        const int32_t seq_tokens = token_end - token_begin;

        const size_t h_begin = blk * kChannelBlock;
        const size_t h_end = std::min(h_begin + kChannelBlock, hidden_size);
        const size_t h_count = h_end - h_begin;
        const size_t state_off = h_begin * window;

        // Each worker thread owns a private [state_stride] row of local_state. Since different
        // (s, blk) pairs may land on the same thread, the row is reused across pairs but always
        // holds only the current task's data.
        const size_t tid = static_cast<size_t>(parallel_get_thread_num());
        float* thread_local_state = local_state + tid * state_stride;

        // Promote only the channel slice this task owns from the state table to f32.
        const int32_t read_physical_block = block_indices[blk_begin];
        cvt_copy(thread_local_state + state_off,
                 conv_state_table + static_cast<size_t>(read_physical_block) * state_stride + state_off,
                 /*m=*/size_t{1},
                 /*n=*/h_count * window,
                 /*src_stride=*/h_count * window,
                 /*dst_stride=*/h_count * window);

#    if defined(HAVE_AVX512F)
        constexpr size_t simd_step = vec_len_f32_avx512;
#    else
        constexpr size_t simd_step = vec_len_f32_avx2;
#    endif
        // From the token that has window - 1 predecessors in this call, every tap is a row of input_embeds, so the
        // taps are read from there instead of from a state that is shifted per channel. The state is rebuilt from
        // those rows only when it is flushed. Weights and bias are converted once per task. Earlier tokens, and
        // channel blocks with a scalar tail, keep the state-based path below.
        const bool direct_taps = (h_count % simd_step == 0) && seq_tokens >= static_cast<int32_t>(window);
        float wt_direct[kMaxFastTaps][kChannelBlock];
        float bias_direct[kChannelBlock];
        if (direct_taps) {
            for (size_t i = 0; i < h_count; i++) {
                const DataT* weight_h = conv_weight + (h_begin + i) * num_taps;
                for (size_t k = 0; k < num_taps; k++) {
                    wt_direct[k][i] = static_cast<float>(weight_h[k]);
                }
                bias_direct[i] = has_bias ? static_cast<float>(conv_bias[h_begin + i]) : 0.0F;
            }
        }

        for (int32_t t = 0; t < seq_tokens; t++) {
            const size_t token_idx = static_cast<size_t>(token_begin) + static_cast<size_t>(t);
            const auto* token_ptr = input_embeds + token_idx * hidden_size;
            auto* out_ptr = output_embeds + token_idx * hidden_size;

            if (direct_taps && static_cast<size_t>(t) + 1 >= window) {
                // Tap k reads the token (window - 1 - k * dilation) positions back.
                const DataT* oldest_ptr = token_ptr - (window - 1) * hidden_size;
                for (size_t i = 0; i < h_count; i += simd_step) {
#    if defined(HAVE_AVX512F)
                    auto acc = _mm512_loadu_ps(bias_direct + i);
                    for (size_t k = 0; k < num_taps; k++) {
                        acc = _mm512_fmadd_ps(mm512_uni_loadu_ps(oldest_ptr + k * dilation * hidden_size + h_begin + i),
                                              _mm512_loadu_ps(wt_direct[k] + i),
                                              acc);
                    }
                    mm512_uni_storeu_ps(out_ptr + h_begin + i, acc);
#    else
                    auto acc = _mm256_loadu_ps(bias_direct + i);
                    for (size_t k = 0; k < num_taps; k++) {
                        acc = _mm256_fmadd_ps(mm256_uni_loadu_ps(oldest_ptr + k * dilation * hidden_size + h_begin + i),
                                              _mm256_loadu_ps(wt_direct[k] + i),
                                              acc);
                    }
                    mm256_uni_storeu_ps(out_ptr + h_begin + i, acc);
#    endif
                }

                if (auto* dst = get_flush_dst(conv_state_table,
                                              block_indices,
                                              blk_begin,
                                              block_span,
                                              prev_nums,
                                              seq_interval,
                                              t,
                                              seq_tokens,
                                              state_stride,
                                              state_off)) {
                    // The state is the window's input rows. Later tokens of this task take this path too, so the
                    // local state is not needed any more: with the table's type the rows go straight into it.
                    const DataT* src = oldest_ptr + h_begin;
                    const auto copy_rows = [&](auto* state) {
                        for (size_t i = 0; i < h_count; i++) {
                            for (size_t w = 0; w < window; w++) {
                                state[i * window + w] = src[w * hidden_size + i];
                            }
                        }
                    };
                    if constexpr (std::is_same_v<DataT, StateType>) {
                        copy_rows(dst);
                    } else {
                        const size_t write_count = h_count * window;
                        copy_rows(thread_local_state + state_off);
                        cvt_copy(dst,
                                 thread_local_state + state_off,
                                 /*m=*/size_t{1},
                                 /*n=*/write_count,
                                 /*src_stride=*/write_count,
                                 /*dst_stride=*/write_count);
                    }
                }
                continue;
            }

            // SIMD-accelerated paths for num_taps 3 and 4.
            // Each path: shift state, gather into aligned buffers, vectorized MAC, scalar tail.
            size_t h = h_begin;

#    if defined(HAVE_AVX512F)
            const auto simd_loadu = [](const float* p) {
                return mm512_uni_loadu_ps(p);
            };
            const auto simd_fmadd = [](__m512 a, __m512 b, __m512 c) {
                return _mm512_fmadd_ps(a, b, c);
            };
#    else
            const auto simd_loadu = [](const float* p) {
                return mm256_uni_loadu_ps(p);
            };
            const auto simd_fmadd = [](__m256 a, __m256 b, __m256 c) {
                return _mm256_fmadd_ps(a, b, c);
            };
#    endif
            for (; h + simd_step <= h_end; h += simd_step) {
                float st[kMaxFastTaps][simd_step];
                float wt[kMaxFastTaps][simd_step];
                float bias_buf[simd_step];
                for (size_t i = 0; i < simd_step; i++) {
                    const size_t ch = h + i;
                    float* state_h = thread_local_state + ch * window;
                    for (size_t k = 0; k + 1 < window; k++) {
                        state_h[k] = state_h[k + 1];
                    }
                    state_h[window - 1] = static_cast<float>(token_ptr[ch]);
                    for (size_t k = 0; k < num_taps; k++) {
                        st[k][i] = state_h[k * dilation];
                    }
                    const DataT* weight_h = conv_weight + ch * num_taps;
                    for (size_t k = 0; k < num_taps; k++) {
                        wt[k][i] = static_cast<float>(weight_h[k]);
                    }
                    bias_buf[i] = has_bias ? static_cast<float>(conv_bias[ch]) : 0.0F;
                }
                auto acc = simd_loadu(bias_buf);
                for (size_t k = 0; k < num_taps; k++) {
                    acc = simd_fmadd(simd_loadu(st[k]), simd_loadu(wt[k]), acc);
                }
#    if defined(HAVE_AVX512F)
                mm512_uni_storeu_ps(out_ptr + h, acc);
#    else
                mm256_uni_storeu_ps(out_ptr + h, acc);
#    endif
            }

            // Scalar tail for remaining channels
            conv1d_scalar(thread_local_state,
                          token_ptr,
                          conv_weight,
                          conv_bias,
                          has_bias,
                          out_ptr,
                          h,
                          h_end,
                          num_taps,
                          dilation,
                          window);

            maybe_flush_state(conv_state_table,
                              thread_local_state,
                              block_indices,
                              blk_begin,
                              block_span,
                              prev_nums,
                              seq_interval,
                              t,
                              seq_tokens,
                              state_stride,
                              state_off,
                              h_count,
                              window);
        }
    });
#endif
}

}  // namespace

void paged_causal_conv1d_exec(const void* input_embeds,
                              void* conv_state_table,
                              const void* conv_weight,
                              const void* conv_bias,
                              const bool has_bias,
                              const int32_t* subsequence_begins,
                              const int32_t* block_indices,
                              const int32_t* block_indices_begins,
                              const int32_t* past_lens,
                              const int32_t* cache_interval,
                              void* output_embeds,
                              const size_t batch_size_in_tokens,
                              const size_t hidden_size,
                              const size_t num_taps,
                              const size_t dilation,
                              const size_t seq_count,
                              const ov::element::Type data_precision,
                              const ov::element::Type state_precision,
                              float* local_state,
                              const ov::intel_cpu::CpuParallelPtr& cpu_parallel) {
    // Dispatch one of the 9 supported (data, state) precision combinations to the kernel.
    // `data_tag`/`state_tag` carry the types via pointer tags; their nullptr values are never
    // dereferenced.
    auto run = [&](auto* data_tag, auto* state_tag) {
        using DataT = std::remove_pointer_t<decltype(data_tag)>;
        using StateT = std::remove_pointer_t<decltype(state_tag)>;
        paged_causal_conv1d_optimized(static_cast<const DataT*>(input_embeds),
                                      static_cast<StateT*>(conv_state_table),
                                      static_cast<const DataT*>(conv_weight),
                                      has_bias ? static_cast<const DataT*>(conv_bias) : nullptr,
                                      has_bias,
                                      subsequence_begins,
                                      block_indices,
                                      block_indices_begins,
                                      past_lens,
                                      cache_interval,
                                      static_cast<DataT*>(output_embeds),
                                      batch_size_in_tokens,
                                      hidden_size,
                                      num_taps,
                                      dilation,
                                      seq_count,
                                      local_state,
                                      cpu_parallel);
    };

    auto* const f32_tag = static_cast<float*>(nullptr);
    auto* const f16_tag = static_cast<ov::float16*>(nullptr);
    auto* const bf16_tag = static_cast<ov::bfloat16*>(nullptr);

    if (data_precision == ov::element::f32 && state_precision == ov::element::f32) {
        run(f32_tag, f32_tag);
    } else if (data_precision == ov::element::f32 && state_precision == ov::element::f16) {
        run(f32_tag, f16_tag);
    } else if (data_precision == ov::element::f32 && state_precision == ov::element::bf16) {
        run(f32_tag, bf16_tag);
    } else if (data_precision == ov::element::f16 && state_precision == ov::element::f32) {
        run(f16_tag, f32_tag);
    } else if (data_precision == ov::element::f16 && state_precision == ov::element::f16) {
        run(f16_tag, f16_tag);
    } else if (data_precision == ov::element::f16 && state_precision == ov::element::bf16) {
        run(f16_tag, bf16_tag);
    } else if (data_precision == ov::element::bf16 && state_precision == ov::element::f32) {
        run(bf16_tag, f32_tag);
    } else if (data_precision == ov::element::bf16 && state_precision == ov::element::f16) {
        run(bf16_tag, f16_tag);
    } else if (data_precision == ov::element::bf16 && state_precision == ov::element::bf16) {
        run(bf16_tag, bf16_tag);
    } else {
        OPENVINO_ASSERT(false,
                        "PagedCausalConv1D: unsupported (input_embeds, conv_state_table) precision pair (",
                        data_precision,
                        ", ",
                        state_precision,
                        "). Expected each of f32/f16/bf16.");
    }
}

}  // namespace ov::Extensions::Cpu::XARCH
