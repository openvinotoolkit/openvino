// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Statistics kernel of OV_GPU_VALIDATE_OUTPUT_BUFFER (debug feature, built by debug_buffer_inspect_gpu.cpp).
// One kernel per data type, selected by the macros of the jit header: BUFFER_STATS_ENTRY, BUFFER_STATS_WG_SIZE,
// BUFFER_STATS_IS_INT and BUFFER_STATS_LOAD.
// All data type variants are compiled in one program, so the typedefs and functions are guarded.
// The structs must match buffer_stats_term / buffer_stats_params / buffer_stats_partial (static_asserts in
// debug_buffer_inspect_gpu.cpp).
//
// Not packed buffers are enumerated in memory order by counting over the terms of buffer_offset_formula.
// A term is one memory axis: a dim, or a part of a blocked dim (e.g. fs and fsv4 of f in b_fs_yx_fsv4). The kernel
// numbers the terms from the innermost axis (term 0 = pitch 1), the reverse of buffer_offset_formula.
// Four indices are used:
//   term number t        (0 .. n_terms-1): selects a term.
//   term index v_t       (0 .. size_t-1) : position of the element along term t, stored in idx[t].
//   enumerated index e   (0 .. total-1)  : position of the element in memory order without padding, counted with
//                                          v_0 changing fastest: e = v_0 + size_0 * (v_1 + size_1 * (v_2 + ...)).
//   logical order index  (0 .. count-1)  : position of the element when the logical coords are read row-major
//                                          (g, b, f, w, z, y, x; x fastest), independent of the format. first_bad is
//                                          reported in this order, as the host path does.
// The element with term indices (v_0, ..., v_{n_terms-1}) has
//   memory offset        = base + sum_t v_t * pitch_t
//   logical order index  = sum_t v_t * logical_order_mul_t
// Block fill: if a dim size is not a multiple of its block size, the last block is padded up to the block size, and
// the padded slots hold no element (e.g. f = 6 with fsv4 takes 8 slots; f = 6 and 7 are block fill). They are counted
// but skipped: an element is block fill iff its coord in the dim (sum_t v_t * divisor_t over the terms of the dim) is
// >= the logical size of the dim.
//
// Example: b_fs_yx_fsv4 with shape (b, f, y, x) = (1, 6, 1, 2): term 0 = fsv4 (size 4, pitch 1, divisor 1),
// term 1 = x (size 2, pitch 4), term 2 = fs (size 2, pitch 8, divisor 4); b and y have no term (size 1).
// The element (f=5, x=1) has term indices (1, 1, 1), e = 13, memory offset 13, logical order index 5 * 2 + 1 = 11.
// Term indices (3, 0, 1) give coord f = 3 + 1 * 4 = 7 >= 6: block fill.

#define BUFFER_STATS_MAX_TERMS           8
#define BUFFER_STATS_MAX_BLOCK_FILL_DIMS 2  // Current formats block at most 2 dims (e.g. bs_fs_yx_bsv16_fsv16)
#define BUFFER_STATS_NONE                LONG_MAX

#ifndef BUFFER_STATS_COMMON
#    define BUFFER_STATS_COMMON

// One term of buffer_offset_formula as used by the kernel.
typedef struct {
    long pitch;
    long logical_order_mul;            // divisor * (logical order stride of the dim)
    int size;                          // number of term index values (v_t in [0, size), >= 1)
    int divisor;                       // coord increment per term index (term divisor)
    int step;                          // term index advance per iteration (global work size split into term indices)
    int index_of_dim_with_block_fill;  // -1: the dim of the term has no block fill
} buffer_stats_term;

/// Term with no effect: its index is always 0 (size 1) and it adds nothing to offset, order and coord.
__constant buffer_stats_term unused_term = {.pitch = 0, .logical_order_mul = 0, .size = 1, .divisor = 0, .step = 0, .index_of_dim_with_block_fill = -1};

// Kernel input: layout of the buffer.
typedef struct {
    long total;  // number of enumerated elements (packed: element count, else product of term sizes)
    long base;   // memory offset of the first element
    // A slot holds an element iff its coord in each dim with block fill < logical size of the dim (unused: LONG_MAX)
    long logical_size_of_dim_with_block_fill[BUFFER_STATS_MAX_BLOCK_FILL_DIMS];
    int n_terms;  // 0: packed buffer, element e is at offset base + e and its order index is e
    buffer_stats_term terms[BUFFER_STATS_MAX_TERMS];
} buffer_stats_params;

// Kernel output: statistics of a set of elements, updated per work-item, merged over the work-group and written as the
// partial record of the work-group. order index = memory index (packed) or logical order index (otherwise).
typedef struct {
    long inf_count;
    long nan_count;
    long first_bad;        // smallest order index of an inf/nan (BUFFER_STATS_NONE: no inf/nan)
    float val_min;         // finite minimum (FLT_MAX: no finite element)
    float val_max;         // finite maximum (-FLT_MAX: no finite element)
    int first_bad_is_inf;  // the inf/nan at first_bad is an inf
} buffer_stats_partial;

/// Stat with no element: counts 0, first_bad BUFFER_STATS_NONE, min/max at the opposite limits.
__constant buffer_stats_partial
    empty_stat = {.inf_count = 0, .nan_count = 0, .first_bad = BUFFER_STATS_NONE, .val_min = FLT_MAX, .val_max = -FLT_MAX, .first_bad_is_inf = 0};

/// Splits the enumerated index e into the term indices (term number 0 = least significant).
/// @param[out] idx
inline void to_term_index(long e, const __private buffer_stats_term* terms, __private int* idx) {
#    pragma unroll
    for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
        idx[t] = (int)(e % terms[t].size);
        e /= terms[t].size;
    }
}

/// Memory offset and logical order index of the element at the term indices idx.
/// @param[out] offset, order
/// @return false if the element is block fill (its coord in a dim with block fill >= logical size of the dim).
inline bool term_index_to_offset(const __private int* idx,
                                 const __private buffer_stats_term* terms,
                                 const __private long* logical_size_of_dim_with_block_fill,
                                 long base,
                                 __private long* offset,
                                 __private long* order) {
    long off = base;
    long ord = 0;
    long coord_of_dim_with_block_fill[BUFFER_STATS_MAX_BLOCK_FILL_DIMS];
#    pragma unroll
    for (int k = 0; k < BUFFER_STATS_MAX_BLOCK_FILL_DIMS; ++k) {
        coord_of_dim_with_block_fill[k] = 0;
    }
#    pragma unroll
    for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
        off += (long)idx[t] * terms[t].pitch;
        ord += (long)idx[t] * terms[t].logical_order_mul;
        if (terms[t].index_of_dim_with_block_fill >= 0) {
            const long c = (long)idx[t] * terms[t].divisor;
#    pragma unroll
            for (int k = 0; k < BUFFER_STATS_MAX_BLOCK_FILL_DIMS; ++k) {
                coord_of_dim_with_block_fill[k] += (terms[t].index_of_dim_with_block_fill == k) ? c : 0;
            }
        }
    }
    bool holds_element = true;
#    pragma unroll
    for (int k = 0; k < BUFFER_STATS_MAX_BLOCK_FILL_DIMS; ++k) {
        holds_element = holds_element && (coord_of_dim_with_block_fill[k] < logical_size_of_dim_with_block_fill[k]);
    }
    *offset = off;
    *order = ord;
    return holds_element;
}

/// Advances idx to the next element of this work-item (global size elements ahead): adds the term steps (the global
/// size split into term indices) with carry, so the loop needs no division.
/// @param[in,out] idx
inline void advance_term_index(__private int* idx, const __private buffer_stats_term* terms) {
    int carry = 0;
#    pragma unroll
    for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
        const int v = idx[t] + terms[t].step + carry;
        carry = v >= terms[t].size ? 1 : 0;
        idx[t] = carry ? v - terms[t].size : v;
    }
}

/// Updates stat with an integer element
/// @param[in,out] stat
inline void update_stat_int(__private buffer_stats_partial* stat, int value) {
    stat->val_min = fmin(stat->val_min, (float)value);
    stat->val_max = fmax(stat->val_max, (float)value);
}

/// Updates stat with a float element at order index order.
/// @param[in,out] stat
inline void update_stat_float(__private buffer_stats_partial* stat, float value, long order) {
    if (!isfinite(value)) {
        const int is_nan = isnan(value) ? 1 : 0;
        // Workaround for isinf(nan) == true bug on Intel GPUs
        const int is_inf = (!isfinite(value) && !isnan(value)) ? 1 : 0;
        stat->nan_count += is_nan;
        stat->inf_count += is_inf;
        if (order < stat->first_bad) {
            stat->first_bad = order;
            stat->first_bad_is_inf = is_inf;
        }
        return;
    }
    stat->val_min = fmin(stat->val_min, value);
    stat->val_max = fmax(stat->val_max, value);
}

/// Merges other into stat. Same rules as buffer_stats_merge_partials on the host.
/// @param[in,out] stat
inline void merge_stat(__local buffer_stats_partial* stat, const __local buffer_stats_partial* other) {
    stat->val_min = fmin(stat->val_min, other->val_min);
    stat->val_max = fmax(stat->val_max, other->val_max);
    stat->inf_count += other->inf_count;
    stat->nan_count += other->nan_count;
    if (other->first_bad < stat->first_bad) {
        stat->first_bad = other->first_bad;
        stat->first_bad_is_inf = other->first_bad_is_inf;
    }
}

#endif  // BUFFER_STATS_COMMON

// Loads the element at memory offset OFF (order index ORD) and updates STAT with it. A macro because BUFFER_STATS_LOAD is
// per data type and all variants share one program (a per type function would be defined several times).
#if BUFFER_STATS_IS_INT
#    define BUFFER_STATS_UPDATE(STAT, OFF, ORD) update_stat_int((STAT), BUFFER_STATS_LOAD(data, (OFF)))
#else
#    define BUFFER_STATS_UPDATE(STAT, OFF, ORD) update_stat_float((STAT), BUFFER_STATS_LOAD(data, (OFF)), (ORD))
#endif

/// Computes the statistics of the buffer data with the layout p, one partial record per work-group.
/// @param[out] partials
__attribute__((reqd_work_group_size(BUFFER_STATS_WG_SIZE, 1, 1))) __kernel void BUFFER_STATS_ENTRY(const __global uchar* data,
                                                                                                   const __global buffer_stats_params* p,
                                                                                                   __global buffer_stats_partial* partials) {
    const long total = p->total;
    const long base = p->base;
    const int n_terms = p->n_terms;
    const long gid = (long)get_global_id(0);
    const long gsize = (long)get_global_size(0);
    const int lid = (int)get_local_id(0);

    buffer_stats_partial stat = empty_stat;

    if (n_terms == 0) {
        // Packed: linear memory order, order index = memory index
        for (long e = gid; e < total; e += gsize) {
            BUFFER_STATS_UPDATE(&stat, base + e, e);
        }
    } else {
        // Pads the terms to BUFFER_STATS_MAX_TERMS with unused_term, so the term loops have a fixed count
        buffer_stats_term terms[BUFFER_STATS_MAX_TERMS];
#pragma unroll
        for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
            terms[t] = (t < n_terms) ? p->terms[t] : unused_term;
        }
        long logical_size_of_dim_with_block_fill[BUFFER_STATS_MAX_BLOCK_FILL_DIMS];
#pragma unroll
        for (int k = 0; k < BUFFER_STATS_MAX_BLOCK_FILL_DIMS; ++k) {
            logical_size_of_dim_with_block_fill[k] = p->logical_size_of_dim_with_block_fill[k];
        }
        int idx[BUFFER_STATS_MAX_TERMS];
        to_term_index(gid, terms, idx);
        for (long e = gid; e < total; e += gsize) {
            long off;
            long ord;
            if (term_index_to_offset(idx, terms, logical_size_of_dim_with_block_fill, base, &off, &ord)) {
                BUFFER_STATS_UPDATE(&stat, off, ord);
            }
            advance_term_index(idx, terms);
        }
    }

    // Work-group tree reduction (fixed order: deterministic)
    __local buffer_stats_partial l_stat[BUFFER_STATS_WG_SIZE];
    l_stat[lid] = stat;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = BUFFER_STATS_WG_SIZE / 2; st > 0; st >>= 1) {
        if (lid < st) {
            merge_stat(&l_stat[lid], &l_stat[lid + st]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partials[get_group_id(0)] = l_stat[0];
    }
}
#undef BUFFER_STATS_UPDATE
