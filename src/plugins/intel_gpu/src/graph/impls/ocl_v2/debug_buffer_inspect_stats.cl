// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// Statistics kernel of OV_GPU_VALIDATE_OUTPUT_BUFFER (debug feature, built by debug_buffer_inspect_gpu.cpp).
// One kernel per data type, selected by the macros of the jit header: BUFFER_STATS_ENTRY, BUFFER_STATS_WG_SIZE,
// BUFFER_STATS_IS_INT and BUFFER_STATS_LOAD.
// All data type variants are compiled in one program, so the typedefs and functions are guarded.
// The structs must match buffer_stats_term / buffer_stats_params / buffer_stats_partial (static_asserts in
// debug_buffer_inspect_gpu.hpp).
//
// Not packed buffers are enumerated in memory order by counting over the terms of buffer_offset_formula, sorted by pitch
// (term 0 = smallest pitch). Term t has an index v_t in [0, size_t). For the element at (v_0, ..., v_{n-1}):
//   memory offset        = base + sum_t v_t * pitch_t
//   coord[dim_t]         = sum_t v_t * divisor_t (sum over the terms of that dim)
//   logical order index  = sum_t v_t * logical_order_mul_t

#define BUFFER_STATS_MAX_TERMS 8
#define BUFFER_STATS_MAX_CHECKS 4
#define BUFFER_STATS_NONE LONG_MAX

#ifndef BUFFER_STATS_COMMON
#define BUFFER_STATS_COMMON

typedef struct {
    long pitch;
    long logical_order_mul;
    int size;
    int divisor;
    int step;
    int check_slot;
} buffer_stats_term;

typedef struct {
    long total;
    long base;
    long check_limit[BUFFER_STATS_MAX_CHECKS];
    int n_terms;
    buffer_stats_term terms[BUFFER_STATS_MAX_TERMS];
} buffer_stats_params;

// Statistics of a set of elements: accumulated per work-item, merged over the work-group and written as the partial
// record of the work-group.
typedef struct {
    long inf_count;
    long nan_count;
    long first_bad;           // smallest order index of an inf/nan (BUFFER_STATS_NONE: no inf/nan)
    long first_zero;          // smallest order index of a zero (BUFFER_STATS_NONE: no zero)
    float val_min;            // finite minimum (FLT_MAX: no finite element)
    float val_max;            // finite maximum (-FLT_MAX: no finite element)
    int first_bad_is_inf;     // the inf/nan at first_bad is an inf
    int first_zero_negative;  // the zero at first_zero is -0
} buffer_stats_partial;

// Splits the enumerated index e into the term indices idx (term 0 = least significant).
inline void buffer_stats_split_index(long e, const __private buffer_stats_term* terms, __private int* idx) {
    #pragma unroll
    for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
        idx[t] = (int)(e % terms[t].size);
        e /= terms[t].size;
    }
}

// Memory offset and logical order index of the element at the term indices idx.
// Returns false if the element is block fill (coord of a blocked dim >= its logical size).
inline bool buffer_stats_locate(const __private int* idx,
                                const __private buffer_stats_term* terms,
                                const __private long* check_limit,
                                long base,
                                __private long* offset,
                                __private long* order) {
    long off = base;
    long ord = 0;
    long coord[BUFFER_STATS_MAX_CHECKS];
    #pragma unroll
    for (int k = 0; k < BUFFER_STATS_MAX_CHECKS; ++k) {
        coord[k] = 0;
    }
    #pragma unroll
    for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
        off += (long)idx[t] * terms[t].pitch;
        ord += (long)idx[t] * terms[t].logical_order_mul;
        if (terms[t].check_slot >= 0) {
            const long c = (long)idx[t] * terms[t].divisor;
            #pragma unroll
            for (int k = 0; k < BUFFER_STATS_MAX_CHECKS; ++k) {
                coord[k] += (terms[t].check_slot == k) ? c : 0;
            }
        }
    }
    bool valid = true;
    #pragma unroll
    for (int k = 0; k < BUFFER_STATS_MAX_CHECKS; ++k) {
        valid = valid && (coord[k] < check_limit[k]);
    }
    *offset = off;
    *order = ord;
    return valid;
}

// Advances idx to the next element of this work-item (global size elements ahead): adds the term steps (the global size
// split into term indices) with carry, so the loop needs no division.
inline void buffer_stats_advance(__private int* idx, const __private buffer_stats_term* terms) {
    int carry = 0;
    #pragma unroll
    for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
        const int v = idx[t] + terms[t].step + carry;
        carry = v >= terms[t].size ? 1 : 0;
        idx[t] = carry ? v - terms[t].size : v;
    }
}

inline buffer_stats_partial buffer_stats_init(void) {
    buffer_stats_partial acc;
    acc.inf_count = 0;
    acc.nan_count = 0;
    acc.first_bad = BUFFER_STATS_NONE;
    acc.first_zero = BUFFER_STATS_NONE;
    acc.val_min = FLT_MAX;
    acc.val_max = -FLT_MAX;
    acc.first_bad_is_inf = 0;
    acc.first_zero_negative = 0;
    return acc;
}

// Adds an integer element (always finite; the sign of a zero and the order index don't matter).
inline void buffer_stats_add_int(__private buffer_stats_partial* acc, int value) {
    acc->val_min = fmin(acc->val_min, (float)value);
    acc->val_max = fmax(acc->val_max, (float)value);
}

// Adds a float element at order index order.
// The sign of a zero min/max may depend on the order of fmin/fmax; the host sets it from first_zero_negative.
inline void buffer_stats_add_float(__private buffer_stats_partial* acc, float value, long order) {
    if (!isfinite(value)) {
        // inf or nan. Classified with isnan: isinf(nan) returned true here on Intel GPUs (UHD 770, Arc A770)
        const int is_nan = isnan(value) ? 1 : 0;
        acc->nan_count += is_nan;
        acc->inf_count += 1 - is_nan;
        if (order < acc->first_bad) {
            acc->first_bad = order;
            acc->first_bad_is_inf = 1 - is_nan;
        }
        return;
    }
    acc->val_min = fmin(acc->val_min, value);
    acc->val_max = fmax(acc->val_max, value);
    if (value == 0.0f && order < acc->first_zero) {
        acc->first_zero = order;
        acc->first_zero_negative = signbit(value) ? 1 : 0;
    }
}

// Merges other into acc. Same rules as buffer_stats_merge_partials on the host.
inline void buffer_stats_merge(__local buffer_stats_partial* acc, const __local buffer_stats_partial* other) {
    acc->val_min = fmin(acc->val_min, other->val_min);
    acc->val_max = fmax(acc->val_max, other->val_max);
    acc->inf_count += other->inf_count;
    acc->nan_count += other->nan_count;
    if (other->first_bad < acc->first_bad) {
        acc->first_bad = other->first_bad;
        acc->first_bad_is_inf = other->first_bad_is_inf;
    }
    if (other->first_zero < acc->first_zero) {
        acc->first_zero = other->first_zero;
        acc->first_zero_negative = other->first_zero_negative;
    }
}

#endif  // BUFFER_STATS_COMMON

// Loads the element at memory offset OFF (order index ORD) and adds it to ACC. A macro because BUFFER_STATS_LOAD is
// per data type and all variants share one program (a per type function would be defined several times).
#if BUFFER_STATS_IS_INT
#    define BUFFER_STATS_ADD(ACC, OFF, ORD) buffer_stats_add_int((ACC), BUFFER_STATS_LOAD(data, (OFF)))
#else
#    define BUFFER_STATS_ADD(ACC, OFF, ORD) buffer_stats_add_float((ACC), BUFFER_STATS_LOAD(data, (OFF)), (ORD))
#endif

__attribute__((reqd_work_group_size(BUFFER_STATS_WG_SIZE, 1, 1)))
__kernel void BUFFER_STATS_ENTRY(__global const uchar* data, __global const buffer_stats_params* p, __global buffer_stats_partial* partials) {
    const long total = p->total;
    const long base = p->base;
    const int n_terms = p->n_terms;
    const long gid = (long)get_global_id(0);
    const long gsize = (long)get_global_size(0);
    const int lid = (int)get_local_id(0);

    buffer_stats_partial acc = buffer_stats_init();

    if (n_terms == 0) {
        // Packed: linear memory order, order index = memory index
        for (long e = gid; e < total; e += gsize) {
            BUFFER_STATS_ADD(&acc, base + e, e);
        }
    } else {
        // Unused terms are neutral: size 1, index always 0
        buffer_stats_term terms[BUFFER_STATS_MAX_TERMS];
        #pragma unroll
        for (int t = 0; t < BUFFER_STATS_MAX_TERMS; ++t) {
            if (t < n_terms) {
                terms[t] = p->terms[t];
            } else {
                terms[t].pitch = 0;
                terms[t].logical_order_mul = 0;
                terms[t].size = 1;
                terms[t].divisor = 0;
                terms[t].step = 0;
                terms[t].check_slot = -1;
            }
        }
        long check_limit[BUFFER_STATS_MAX_CHECKS];
        #pragma unroll
        for (int k = 0; k < BUFFER_STATS_MAX_CHECKS; ++k) {
            check_limit[k] = p->check_limit[k];
        }
        int idx[BUFFER_STATS_MAX_TERMS];
        buffer_stats_split_index(gid, terms, idx);
        for (long e = gid; e < total; e += gsize) {
            long off;
            long ord;
            if (buffer_stats_locate(idx, terms, check_limit, base, &off, &ord)) {
                BUFFER_STATS_ADD(&acc, off, ord);
            }
            buffer_stats_advance(idx, terms);
        }
    }

    // Work-group tree reduction (fixed order: deterministic)
    __local buffer_stats_partial l_acc[BUFFER_STATS_WG_SIZE];
    l_acc[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int st = BUFFER_STATS_WG_SIZE / 2; st > 0; st >>= 1) {
        if (lid < st) {
            buffer_stats_merge(&l_acc[lid], &l_acc[lid + st]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        partials[get_group_id(0)] = l_acc[0];
    }
}
#undef BUFFER_STATS_ADD
