// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

// Scalars shared by every stage (see dsv4.cpp):
#define SCALARS                                                                                                  \
    int batch, int tokens, int width, int heads, int rows, int row_width, int past, int page, int per_page, int max_rows, \
        int picks, int seq_count, int out_rows

#ifndef DSV4_HELPERS_DEFINED
#define DSV4_HELPERS_DEFINED

inline int find_seq(const __global int* begins, int seq_count, int i) {
    int s = 0;
    while (s + 1 < seq_count && begins[s + 1] <= i)
        ++s;
    return s;
}

inline int page_row(const __global int* blocks, int position, int page, int per_page) {
    return blocks[position / page] * per_page + (position % page) * per_page / page;
}

inline int rows_before(const __global int* past_lens, const __global int* begins, int s, int ratio) {
    int n = 0;
    for (int j = 0; j < s; ++j) {
        const int total = past_lens[j] + begins[j + 1] - begins[j];
        n += total / ratio - past_lens[j] / ratio;
    }
    return n;
}

inline bool row_visible(int row, int ratio, int position) {
    return (row + 1) * ratio - 1 <= position;
}

// Picks the k best of `n` scores (largest first, lower index on ties, finite only), -1 padded.
inline void top_k_scores(const __global float* score, int n, int k, __global int* out) {
    float last_s = INFINITY;
    int last_i = -1;
    for (int j = 0; j < k; ++j) {
        int best = -1;
        float best_s = (-INFINITY);
        for (int i = 0; i < n; ++i) {
            const float s = score[i];
            if (!(s > (-INFINITY)))
                continue;
            const bool after_last = s < last_s || (s == last_s && i > last_i);
            if (!after_last)
                continue;
            if (best < 0 || s > best_s) {
                best = i;
                best_s = s;
            }
        }
        out[j] = best;
        if (best >= 0) {
            last_s = best_s;
            last_i = best;
        } else {
            last_s = (-INFINITY);
            last_i = INT_MAX;
        }
    }
}

// Candidate blocks of one query: the best blocks by their best row, the block of the newest visible row first.
inline void select_blocks(const __global float* score, int n, int visible, int cand_block, int cand_top_k, __global int* out) {
    const int blocks = (n + cand_block - 1) / cand_block;
    const int newest = visible > 0 ? (visible - 1) / cand_block : -1;
    float last_s = INFINITY;
    int last_i = -1;
    for (int j = 0; j < cand_top_k; ++j) {
        int best = -1;
        float best_s = (-INFINITY);
        for (int b = 0; b < blocks; ++b) {
            float s = (-INFINITY);
            for (int r = b * cand_block; r < min(n, (b + 1) * cand_block); ++r)
                if (r < visible)
                    s = fmax(s, score[r]);
            if (b == newest)
                s = INFINITY;
            if (!(s > (-INFINITY)))
                continue;
            if (!(s < last_s || (s == last_s && b > last_i)))
                continue;
            if (best < 0 || s > best_s) {
                best = b;
                best_s = s;
            }
        }
        out[j] = best;
        if (best >= 0) {
            last_s = best_s;
            last_i = best;
        } else {
            last_s = (-INFINITY);
            last_i = INT_MAX;
        }
    }
}

// The a-th selected row of a query if it is visible and not selected earlier, otherwise -1.
inline int attended_pick(const __global int* sel, int a, int rows, int ratio, int position) {
    const int c = sel[a];
    if (c < 0 || c >= rows || !row_visible(c, ratio, position))
        return -1;
    for (int b = 0; b < a; ++b)
        if (sel[b] == c)
            return -1;
    return c;
}

inline bool in_candidates(const __global int* candidates, int k, int block) {
    for (int j = 0; j < k; ++j)
        if (candidates[j] == block)
            return true;
    return false;
}
#endif

#ifdef STAGE_COMPRESS
// kv [B, T, D], score [B, T, D], positions [B, T], carry [B, C, 2D] -> rows [B, R, D], row positions [B, R],
// carry [B, (C + T) % r, 2D]. `past` is C, `out_rows` is R.
KERNEL(dsv4)
(const __global INPUT0_TYPE* kv, const __global INPUT1_TYPE* score, const __global int* positions, const __global INPUT3_TYPE* carry,
 __global OUTPUT_TYPE* out_rows_data, __global int* row_positions, __global OUTPUT2_TYPE* carry_out, SCALARS) {
    const int b = get_global_id(0), j = get_global_id(1), d = get_global_id(2);
    const int rest = (past + tokens) % RATIO;
    if (b >= batch || j >= out_rows + rest || d >= width)
        return;
    if (j < out_rows) {
        float max_score = (-INFINITY);
        for (int i = 0; i < RATIO; ++i) {
            const int k = j * RATIO + i;
            const float s = k < past ? (float)carry[(b * past + k) * 2 * width + width + d] : (float)score[(b * tokens + k - past) * width + d];
            max_score = fmax(max_score, s);
        }
        float sum = 0.f, acc = 0.f;
        for (int i = 0; i < RATIO; ++i) {
            const int k = j * RATIO + i;
            const float s = k < past ? (float)carry[(b * past + k) * 2 * width + width + d] : (float)score[(b * tokens + k - past) * width + d];
            const float v = k < past ? (float)carry[(b * past + k) * 2 * width + d] : (float)kv[(b * tokens + k - past) * width + d];
            const float w = exp(s - max_score);
            sum += w;
            acc += w * v;
        }
        out_rows_data[(b * out_rows + j) * width + d] = (OUTPUT_TYPE)(acc / sum);
        if (d == 0)
            row_positions[b * out_rows + j] = (tokens ? positions[b * tokens] : 0) - past + j * RATIO;
    } else {
        const int k = out_rows * RATIO + (j - out_rows);
        const int o = (b * rest + j - out_rows) * 2 * width;
        if (k < past) {
            carry_out[o + d] = (OUTPUT2_TYPE)carry[(b * past + k) * 2 * width + d];
            carry_out[o + width + d] = (OUTPUT2_TYPE)carry[(b * past + k) * 2 * width + width + d];
        } else {
            carry_out[o + d] = (OUTPUT2_TYPE)kv[(b * tokens + k - past) * width + d];
            carry_out[o + width + d] = (OUTPUT2_TYPE)score[(b * tokens + k - past) * width + d];
        }
    }
}
#endif

#ifdef STAGE_PAGED_COMPRESS_WRITE
// Every new token stores kv | score in its compressor cache slot.
KERNEL(dsv4)
(const __global INPUT0_TYPE* kv, const __global INPUT1_TYPE* score, const __global int* past_lens, const __global int* begins,
 const __global int* blocks, const __global int* block_begins, __global INPUT6_TYPE* cache, __global OUTPUT_TYPE* out_rows_data,
 __global int* row_positions, SCALARS) {
    const int i = get_global_id(0), c = get_global_id(1);
    if (i >= tokens || c >= 2 * width)
        return;
    const int s = find_seq(begins, seq_count, i);
    const int position = past_lens[s] + i - begins[s];
    const int row = page_row(blocks + block_begins[s], position, page, page);
    cache[row * 2 * width + c] = (INPUT6_TYPE)(c < width ? (float)kv[i * width + c] : (float)score[i * width + c - width]);
}
#endif

#ifdef STAGE_PAGED_COMPRESS_POOL
KERNEL(dsv4)
(const __global INPUT0_TYPE* kv, const __global INPUT1_TYPE* score, const __global int* past_lens, const __global int* begins,
 const __global int* blocks, const __global int* block_begins, __global INPUT6_TYPE* cache, __global OUTPUT_TYPE* out_rows_data,
 __global int* row_positions, SCALARS) {
    const int o = get_global_id(0), d = get_global_id(1);
    if (o >= out_rows || d >= width)
        return;
    int s = 0, before = 0;
    for (; s < seq_count; ++s) {
        const int total = past_lens[s] + begins[s + 1] - begins[s];
        const int n = total / RATIO - past_lens[s] / RATIO;
        if (o < before + n)
            break;
        before += n;
    }
    const int c = past_lens[s] / RATIO + o - before;
    const __global int* seq_blocks = blocks + block_begins[s];
    float max_score = (-INFINITY);
    for (int i = 0; i < RATIO; ++i)
        max_score = fmax(max_score, (float)cache[page_row(seq_blocks, c * RATIO + i, page, page) * 2 * width + width + d]);
    float sum = 0.f, acc = 0.f;
    for (int i = 0; i < RATIO; ++i) {
        const int row = page_row(seq_blocks, c * RATIO + i, page, page);
        const float w = exp((float)cache[row * 2 * width + width + d] - max_score);
        sum += w;
        acc += w * (float)cache[row * 2 * width + d];
    }
    out_rows_data[o * width + d] = (OUTPUT_TYPE)(acc / sum);
    if (d == 0)
        row_positions[o] = c * RATIO;
}
#endif

#if defined(STAGE_INDEX_SCORE) || defined(STAGE_PAGED_INDEX_SCORE)
// Sum over heads of relu(q . key) * w for the index key row `key` of query i.
#    define SCORE_KEY(T, KEY)                                                   \
        const __global T* key = KEY;                                           \
        score = 0.f;                                                           \
        for (int h = 0; h < heads; ++h) {                                      \
            float dot = 0.f;                                                   \
            for (int d = 0; d < width; ++d)                                    \
                dot += (float)q[(i * heads + h) * width + d] * (float)key[d];  \
            score += fmax(dot, 0.f) * (float)w[i * heads + h];                 \
        }
#endif

#ifdef STAGE_INDEX_SCORE
// query [B, T, H, Di], weights [B, T, H], comp [B, C, W], positions [B, T] -> scratch [B * T, C].
KERNEL(dsv4)
(const __global INPUT0_TYPE* q, const __global INPUT1_TYPE* w, const __global INPUT2_TYPE* comp, const __global int* positions,
#    if CAND_RESTRICT
 const __global int* candidates_in,
#    endif
 __global int* selected,
#    if CAND_SELECT
 __global int* candidates_out,
#    endif
 __global float* scratch, SCALARS) {
    const int i = get_global_id(0), c = get_global_id(1);
    if (i >= batch * tokens || c >= max_rows)
        return;
    const int b = i / tokens;
    float score = (-INFINITY);
    bool keep = c < rows && row_visible(c, RATIO, positions[i]);
#    if CAND_RESTRICT
    keep = keep && in_candidates(candidates_in + i * CAND_TOP_K, CAND_TOP_K, c / CAND_BLOCK);
#    endif
    if (keep) {
        SCORE_KEY(INPUT2_TYPE, comp + (b * rows + c) * row_width + KEY_OFFSET)
    }
    scratch[(size_t)i * max_rows + c] = score;
}
#endif

#ifdef STAGE_INDEX_SELECT
KERNEL(dsv4)
(const __global INPUT0_TYPE* q, const __global INPUT1_TYPE* w, const __global INPUT2_TYPE* comp, const __global int* positions,
#    if CAND_RESTRICT
 const __global int* candidates_in,
#    endif
 __global int* selected,
#    if CAND_SELECT
 __global int* candidates_out,
#    endif
 __global float* scratch, SCALARS) {
    const int i = get_global_id(0);
    if (i >= batch * tokens)
        return;
#    if CAND_SELECT
    int visible = 0;
    while (visible < rows && row_visible(visible, RATIO, positions[i]))
        ++visible;
    select_blocks(scratch + (size_t)i * max_rows, rows, visible, CAND_BLOCK, CAND_TOP_K, candidates_out + i * CAND_TOP_K);
#    endif
    top_k_scores(scratch + (size_t)i * max_rows, rows, TOP_K, selected + i * TOP_K);
}
#endif

#if defined(STAGE_PAGED_INDEX_SCORE) || defined(STAGE_PAGED_INDEX_SELECT)
#    define PAGED_INDEX_ARGS                                                                                                        \
        const __global INPUT0_TYPE *q, const __global INPUT1_TYPE *w, const __global int *past_lens, const __global int *begins,     \
            const __global int *blocks, const __global int *block_begins, const __global INPUT6_TYPE *cache,                         \
            const __global INPUT7_TYPE *fresh
#    if CAND_RESTRICT
#        define PAGED_INDEX_IN PAGED_INDEX_ARGS, const __global int *candidates_in
#    else
#        define PAGED_INDEX_IN PAGED_INDEX_ARGS
#    endif
#    if CAND_SELECT
#        define PAGED_INDEX_OUT __global int *selected, __global int *candidates_out
#    else
#        define PAGED_INDEX_OUT __global int* selected
#    endif
#endif

#ifdef STAGE_PAGED_INDEX_SCORE
// query [N, H, Di], weights [N, H]; rows before past / ratio come from the cache, later ones from the new rows
// [R, W] when given (otherwise the attention of the source layer already wrote them) -> scratch [N, max_rows].
KERNEL(dsv4)(PAGED_INDEX_IN, PAGED_INDEX_OUT, __global float* scratch, SCALARS) {
    const int i = get_global_id(0), c = get_global_id(1);
    if (i >= tokens || c >= max_rows)
        return;
    const int s = find_seq(begins, seq_count, i);
    const int p = past_lens[s];
    const int position = p + i - begins[s];
    const int seq_rows = (p + begins[s + 1] - begins[s]) / RATIO;
    float score = (-INFINITY);
    bool keep = c < seq_rows && row_visible(c, RATIO, position);
#    if CAND_RESTRICT
    keep = keep && in_candidates(candidates_in + i * CAND_TOP_K, CAND_TOP_K, c / CAND_BLOCK);
#    endif
    const int cached = rows > 0 ? p / RATIO : INT_MAX;
    if (keep && c < cached) {
        SCORE_KEY(INPUT6_TYPE, cache + page_row(blocks + block_begins[s], c * RATIO, per_page * RATIO, per_page) * row_width + KEY_OFFSET)
    } else if (keep) {
        SCORE_KEY(INPUT7_TYPE, fresh + (rows_before(past_lens, begins, s, RATIO) + c - cached) * row_width + KEY_OFFSET)
    }
    scratch[(size_t)i * max_rows + c] = score;
}
#endif

#ifdef STAGE_PAGED_INDEX_SELECT
KERNEL(dsv4)(PAGED_INDEX_IN, PAGED_INDEX_OUT, __global float* scratch, SCALARS) {
    const int i = get_global_id(0);
    if (i >= tokens)
        return;
    const int s = find_seq(begins, seq_count, i);
    const int p = past_lens[s];
    const int seq_rows = (p + begins[s + 1] - begins[s]) / RATIO;
#    if CAND_SELECT
    const int position = p + i - begins[s];
    int visible = 0;
    while (visible < seq_rows && row_visible(visible, RATIO, position))
        ++visible;
    select_blocks(scratch + (size_t)i * max_rows, seq_rows, visible, CAND_BLOCK, CAND_TOP_K, candidates_out + i * CAND_TOP_K);
#    endif
    top_k_scores(scratch + (size_t)i * max_rows, seq_rows, TOP_K, selected + i * TOP_K);
}
#endif

#if defined(STAGE_ATTEND) || defined(STAGE_PAGED_ATTEND)
// Runs the statements for each attended key row `key`: the raw window, then the selected compressed rows.
#    define FOR_EACH_KEY(RAW_T, RAW_KEY, COMP_T, COMP_KEY, ...)                 \
        for (int j = 0; j < n_raw; ++j) {                                       \
            const __global RAW_T* key = RAW_KEY(j);                             \
            __VA_ARGS__                                                         \
        }                                                                       \
        for (int a = 0; RATIO > 0 && a < picks; ++a) {                          \
            const int c = attended_pick(my_sel, a, n_rows, RATIO, position);    \
            if (c < 0)                                                          \
                continue;                                                       \
            const __global COMP_T* key = COMP_KEY(c);                           \
            __VA_ARGS__                                                         \
        }

// Softmax over the attended keys (values = keys) plus a sink logit, for one query head.
#    define ATTEND_KEYS(RAW_T, RAW_KEY, COMP_T, COMP_KEY)                                   \
        float max_logit = sink;                                                             \
        FOR_EACH_KEY(RAW_T, RAW_KEY, COMP_T, COMP_KEY, float dot = 0.f;                     \
                     for (int d = 0; d < width; ++d) dot += qv[d] * (float)key[d];          \
                     max_logit = fmax(max_logit, dot * SCALE);)                             \
        float sum = exp(sink - max_logit);                                                  \
        float acc[HEAD_DIM];                                                                \
        for (int d = 0; d < width; ++d)                                                     \
            acc[d] = 0.f;                                                                   \
        FOR_EACH_KEY(RAW_T, RAW_KEY, COMP_T, COMP_KEY, float dot = 0.f;                     \
                     for (int d = 0; d < width; ++d) dot += qv[d] * (float)key[d];          \
                     const float e = exp(dot * SCALE - max_logit);                          \
                     sum += e;                                                              \
                     for (int d = 0; d < width; ++d) acc[d] += e * (float)key[d];)
#endif

#if defined(STAGE_ATTEND_COPY) || defined(STAGE_ATTEND)
#    define ATTEND_ARGS                                                                                                             \
        const __global INPUT0_TYPE *q, const __global INPUT1_TYPE *kv, const __global INPUT2_TYPE *raw, const __global INPUT3_TYPE *comp, \
            const __global int *sel, const __global INPUT5_TYPE *sinks, const __global int *positions, __global OUTPUT_TYPE *out,     \
            __global OUTPUT1_TYPE *raw_out
#endif

#ifdef STAGE_ATTEND_COPY
// raw [B, P, D] + kv [B, T, D] -> raw_out [B, P + T, D].
KERNEL(dsv4)(ATTEND_ARGS, SCALARS) {
    const int b = get_global_id(0), j = get_global_id(1), d = get_global_id(2);
    if (b >= batch || j >= past + tokens || d >= width)
        return;
    raw_out[(b * (past + tokens) + j) * width + d] =
        (OUTPUT1_TYPE)(j < past ? (float)raw[(b * past + j) * width + d] : (float)kv[(b * tokens + j - past) * width + d]);
}
#endif

#ifdef STAGE_ATTEND
KERNEL(dsv4)(ATTEND_ARGS, SCALARS) {
    const int i = get_global_id(0), h = get_global_id(1);
    if (i >= batch * tokens || h >= heads)
        return;
    const int b = i / tokens;
    const int total = past + tokens;
    const int position = positions[i];
    const int first = max(0, position - WINDOW + 1);
    const int last = min(position, total - 1);
    const int n_raw = last >= first ? last - first + 1 : 0;
    const __global int* my_sel = sel + i * picks;
    const int n_rows = rows;
    const float sink = (float)sinks[h];
    float qv[HEAD_DIM];
    for (int d = 0; d < width; ++d)
        qv[d] = (float)q[(i * heads + h) * width + d];
#    define DENSE_RAW(j) (raw_out + (b * total + first + (j)) * width)
#    define DENSE_COMP(c) (comp + (b * rows + (c)) * row_width)
    ATTEND_KEYS(OUTPUT1_TYPE, DENSE_RAW, INPUT3_TYPE, DENSE_COMP)
    for (int d = 0; d < width; ++d)
        out[(i * heads + h) * width + d] = (OUTPUT_TYPE)(acc[d] / sum);
}
#endif

#if defined(STAGE_PAGED_ATTEND_WRITE) || defined(STAGE_PAGED_ATTEND)
#    define PAGED_ATTEND_ARGS                                                                                                       \
        const __global INPUT0_TYPE *q, const __global INPUT1_TYPE *kv, const __global int *past_lens, const __global int *begins,     \
            const __global int *blocks, const __global int *block_begins, __global INPUT6_TYPE *raw, __global INPUT7_TYPE *comp,      \
            const __global INPUT8_TYPE *fresh, const __global int *sel, const __global INPUT10_TYPE *sinks, __global OUTPUT_TYPE *out
#endif

#ifdef STAGE_PAGED_ATTEND_WRITE
// The cache holds every key and compressed row of the call before any query reads it. Items [0, N) write raw keys,
// items [N, N + R) the new compressed rows.
KERNEL(dsv4)(PAGED_ATTEND_ARGS, SCALARS) {
    const int i = get_global_id(0), d = get_global_id(1);
    if (i < tokens) {
        if (d >= width)
            return;
        const int s = find_seq(begins, seq_count, i);
        const int position = past_lens[s] + i - begins[s];
        raw[page_row(blocks + block_begins[s], position, page, page) * width + d] = (INPUT6_TYPE)kv[i * width + d];
        return;
    }
    const int r = i - tokens;
    if (RATIO <= 0 || r >= rows || d >= row_width)
        return;
    int s = 0, before = 0;
    for (; s < seq_count; ++s) {
        const int total = past_lens[s] + begins[s + 1] - begins[s];
        const int n = total / RATIO - past_lens[s] / RATIO;
        if (r < before + n)
            break;
        before += n;
    }
    const int c = past_lens[s] / RATIO + r - before;
    comp[page_row(blocks + block_begins[s], c * RATIO, page, per_page) * row_width + d] = (INPUT7_TYPE)fresh[r * row_width + d];
}
#endif

#ifdef STAGE_PAGED_ATTEND
KERNEL(dsv4)(PAGED_ATTEND_ARGS, SCALARS) {
    const int i = get_global_id(0), h = get_global_id(1);
    if (i >= tokens || h >= heads)
        return;
    const int s = find_seq(begins, seq_count, i);
    const int p = past_lens[s];
    const int position = p + i - begins[s];
    const int n_rows = RATIO > 0 ? (p + begins[s + 1] - begins[s]) / RATIO : 0;
    const __global int* seq_blocks = blocks + block_begins[s];
    const int first = max(0, position - WINDOW + 1);
    const int n_raw = position - first + 1;
    const __global int* my_sel = sel + i * picks;
    const float sink = (float)sinks[h];
    float qv[HEAD_DIM];
    for (int d = 0; d < width; ++d)
        qv[d] = (float)q[(i * heads + h) * width + d];
#    define PAGED_RAW(j) (raw + page_row(seq_blocks, first + (j), page, page) * width)
#    define PAGED_COMP(c) (comp + page_row(seq_blocks, (c) * RATIO, page, per_page) * row_width)
    ATTEND_KEYS(INPUT6_TYPE, PAGED_RAW, INPUT7_TYPE, PAGED_COMP)
    for (int d = 0; d < width; ++d)
        out[(i * heads + h) * width + d] = (OUTPUT_TYPE)(acc[d] / sum);
}
#endif

#undef SCALARS
#undef PAGED_INDEX_ARGS
#undef PAGED_INDEX_IN
#undef PAGED_INDEX_OUT
#undef SCORE_KEY
#undef FOR_EACH_KEY
#undef ATTEND_KEYS
#undef ATTEND_ARGS
#undef DENSE_RAW
#undef DENSE_COMP
#undef PAGED_ATTEND_ARGS
#undef PAGED_RAW
#undef PAGED_COMP
