// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"
#include "include/batch_headers/sub_group_block_read.cl"

// LSTM sequence for a single direction in two stages:
//  - LSTM_INPUT_PROJECTION: gates[m][n] = B[n] + sum_k x[m][k] * W[n][k] for all time steps at once,
//    where m = batch * SEQ_LEN + time step and n = gate * HIDDEN_SIZE + hidden unit.
//  - LSTM_RECURRENCE: one launch per time step adds sum_j h_prev[b][j] * R[n][j] to the gates and updates the states.
// Both are GEMMs of rows contiguous in k. A sub-group computes a tile of them: its lanes split k with block reads,
// so lane l holds the elements k + l + i * SUBGROUP_SIZE of every row, and the sums are reduced over the sub-group.
// Gates, sums and the running cell state are kept in ACCUMULATOR_TYPE (f32).

#define ACC_VEC_TYPE MAKE_VECTOR_TYPE(ACCUMULATOR_TYPE, BLOCK_K)
#define TO_ACC_VEC_TYPE(v) CAT(convert_, ACC_VEC_TYPE)(v)

inline ACCUMULATOR_TYPE FUNC(dot)(ACC_VEC_TYPE a, ACC_VEC_TYPE b, ACCUMULATOR_TYPE acc) {
    acc = mad(a.s0, b.s0, acc);
    acc = mad(a.s1, b.s1, acc);
    acc = mad(a.s2, b.s2, acc);
    acc = mad(a.s3, b.s3, acc);
#if BLOCK_K == 8
    acc = mad(a.s4, b.s4, acc);
    acc = mad(a.s5, b.s5, acc);
    acc = mad(a.s6, b.s6, acc);
    acc = mad(a.s7, b.s7, acc);
#endif
    return acc;
}

#ifdef LSTM_INPUT_PROJECTION

// A sub-group computes TILE_M rows of SUBGROUP_SIZE columns, and lane n stores column n.
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(lstm_seq_opt)(const __global INPUT0_TYPE* x,
                     const __global INPUT3_TYPE* W,
                     const __global INPUT5_TYPE* B,
                     __global ACCUMULATOR_TYPE* gates) {
    const uint lane = get_sub_group_local_id();
    const uint m0 = (uint)get_group_id(1) * TILE_M;
    const uint n0 = ((uint)get_group_id(2) * get_num_sub_groups() + get_sub_group_id()) * SUBGROUP_SIZE;

    // Rows past the last one read the last row, and their results are dropped.
    const __global INPUT0_TYPE* x_rows[TILE_M];
    unroll_for (uint m = 0; m < TILE_M; ++m) {
        x_rows[m] = x + min(m0 + m, (uint)(ROWS - 1)) * INPUT_SIZE;
    }

    ACCUMULATOR_TYPE acc[TILE_M][SUBGROUP_SIZE];
    unroll_for (uint m = 0; m < TILE_M; ++m) {
        unroll_for (uint n = 0; n < SUBGROUP_SIZE; ++n) {
            acc[m][n] = ACCUMULATOR_VAL_ZERO;
        }
    }

    uint k = 0;
    for (; k + BLOCK_K * SUBGROUP_SIZE <= INPUT_SIZE; k += BLOCK_K * SUBGROUP_SIZE) {
        ACC_VEC_TYPE x_vals[TILE_M];
        unroll_for (uint m = 0; m < TILE_M; ++m) {
            x_vals[m] = TO_ACC_VEC_TYPE(BLOCK_READN(INPUT0_TYPE, BLOCK_K, x_rows[m], k));
        }
        unroll_for (uint n = 0; n < SUBGROUP_SIZE; ++n) {
            const ACC_VEC_TYPE w_vals = TO_ACC_VEC_TYPE(BLOCK_READN(INPUT3_TYPE, BLOCK_K, W + (n0 + n) * INPUT_SIZE, k));
            unroll_for (uint m = 0; m < TILE_M; ++m) {
                acc[m][n] = FUNC_CALL(dot)(x_vals[m], w_vals, acc[m][n]);
            }
        }
    }
    for (; k < INPUT_SIZE; k += SUBGROUP_SIZE) {
        ACCUMULATOR_TYPE x_vals[TILE_M];
        unroll_for (uint m = 0; m < TILE_M; ++m) {
            x_vals[m] = TO_ACCUMULATOR_TYPE(BLOCK_READN(INPUT0_TYPE, 1, x_rows[m], k));
        }
        unroll_for (uint n = 0; n < SUBGROUP_SIZE; ++n) {
            const ACCUMULATOR_TYPE w_val = TO_ACCUMULATOR_TYPE(BLOCK_READN(INPUT3_TYPE, 1, W + (n0 + n) * INPUT_SIZE, k));
            unroll_for (uint m = 0; m < TILE_M; ++m) {
                acc[m][n] = mad(x_vals[m], w_val, acc[m][n]);
            }
        }
    }

    const ACCUMULATOR_TYPE bias = TO_ACCUMULATOR_TYPE(B[n0 + lane]);
    unroll_for (uint m = 0; m < TILE_M; ++m) {
        ACCUMULATOR_TYPE result = ACCUMULATOR_VAL_ZERO;
        unroll_for (uint n = 0; n < SUBGROUP_SIZE; ++n) {
            const ACCUMULATOR_TYPE sum = sub_group_reduce_add(acc[m][n]);
            result = lane == n ? sum : result;
        }
        if (m0 + m < ROWS) {
            gates[(m0 + m) * GATES_SIZE + n0 + lane] = result + bias;
        }
    }
}

#endif  // LSTM_INPUT_PROJECTION

#ifdef LSTM_RECURRENCE

// Hidden units per sub-group. With TILE_B <= SUBGROUP_SIZE / HIDDEN_TILE, lane i * HIDDEN_TILE + j updates
// batch b0 + i and hidden unit h0 + j.
#define HIDDEN_TILE 2
#define GATE_ROWS (4 * HIDDEN_TILE)

inline ACCUMULATOR_TYPE FUNC(sigmoid)(ACCUMULATOR_TYPE v) {
    return ACCUMULATOR_VAL_ONE / (ACCUMULATOR_VAL_ONE + exp(-v));
}

// Clamped in the type of the input, so that an i64 length does not wrap before the clamp.
inline uint FUNC(get_seq_length)(const __global INPUT6_TYPE* sequence_lengths, uint b) {
    return (uint)clamp(sequence_lengths[b], (INPUT6_TYPE)0, (INPUT6_TYPE)SEQ_LEN);
}

// `step` is the index of the launch; the time step it processes depends on the direction and the sequence length.
REQD_SUB_GROUP_SIZE(SUBGROUP_SIZE)
KERNEL(lstm_seq_opt)(const __global INPUT1_TYPE* initial_hidden_state,
                     const __global INPUT2_TYPE* initial_cell_state,
                     const __global INPUT4_TYPE* R,
                     const __global INPUT6_TYPE* sequence_lengths,
                     const __global ACCUMULATOR_TYPE* gates,
                     __global ACCUMULATOR_TYPE* cell_state,
                     __global OUTPUT_TYPE* hidden_history,
                     __global OUTPUT1_TYPE* hidden_state,
                     __global OUTPUT2_TYPE* last_cell_state,
                     const uint step) {
    const uint lane = get_sub_group_local_id();
    const uint b0 = (uint)get_group_id(1) * TILE_B;
    const uint h0 = ((uint)get_group_id(2) * get_num_sub_groups() + get_sub_group_id()) * HIDDEN_TILE;

    // Rows of R for the f, i, z and o gates of the hidden units h0 .. h0 + HIDDEN_TILE - 1.
    const __global INPUT4_TYPE* r_rows[GATE_ROWS];
    unroll_for (uint j = 0; j < HIDDEN_TILE; ++j) {
        r_rows[0 * HIDDEN_TILE + j] = R + (GATE_OFFSET_F + h0 + j) * HIDDEN_SIZE;
        r_rows[1 * HIDDEN_TILE + j] = R + (GATE_OFFSET_I + h0 + j) * HIDDEN_SIZE;
        r_rows[2 * HIDDEN_TILE + j] = R + (GATE_OFFSET_Z + h0 + j) * HIDDEN_SIZE;
        r_rows[3 * HIDDEN_TILE + j] = R + (GATE_OFFSET_O + h0 + j) * HIDDEN_SIZE;
    }

    // Hidden state of the previous time step. Batches past the last one and finished sequences read the initial
    // state, which is always valid memory, and their results are dropped.
    const __global OUTPUT_TYPE* h_rows[TILE_B];
    unroll_for (uint i = 0; i < TILE_B; ++i) {
        const uint b = min(b0 + i, (uint)(BATCH - 1));
        const uint seq_length = FUNC_CALL(get_seq_length)(sequence_lengths, b);
#if DIRECTION_REVERSE
        const uint t_prev = seq_length - step;
#else
        const uint t_prev = step - 1;
#endif
        h_rows[i] = (step == 0 || step >= seq_length) ? (const __global OUTPUT_TYPE*)(initial_hidden_state + b * HIDDEN_SIZE)
                                                      : hidden_history + (b * SEQ_LEN + t_prev) * HIDDEN_SIZE;
    }

    ACCUMULATOR_TYPE acc[TILE_B][GATE_ROWS];
    unroll_for (uint i = 0; i < TILE_B; ++i) {
        unroll_for (uint n = 0; n < GATE_ROWS; ++n) {
            acc[i][n] = ACCUMULATOR_VAL_ZERO;
        }
    }

    uint k = 0;
    for (; k + BLOCK_K * SUBGROUP_SIZE <= HIDDEN_SIZE; k += BLOCK_K * SUBGROUP_SIZE) {
        ACC_VEC_TYPE h_vals[TILE_B];
        unroll_for (uint i = 0; i < TILE_B; ++i) {
            h_vals[i] = TO_ACC_VEC_TYPE(BLOCK_READN(OUTPUT_TYPE, BLOCK_K, h_rows[i], k));
        }
        unroll_for (uint n = 0; n < GATE_ROWS; ++n) {
            const ACC_VEC_TYPE r_vals = TO_ACC_VEC_TYPE(BLOCK_READN(INPUT4_TYPE, BLOCK_K, r_rows[n], k));
            unroll_for (uint i = 0; i < TILE_B; ++i) {
                acc[i][n] = FUNC_CALL(dot)(h_vals[i], r_vals, acc[i][n]);
            }
        }
    }
    for (; k < HIDDEN_SIZE; k += SUBGROUP_SIZE) {
        ACCUMULATOR_TYPE h_vals[TILE_B];
        unroll_for (uint i = 0; i < TILE_B; ++i) {
            h_vals[i] = TO_ACCUMULATOR_TYPE(BLOCK_READN(OUTPUT_TYPE, 1, h_rows[i], k));
        }
        unroll_for (uint n = 0; n < GATE_ROWS; ++n) {
            const ACCUMULATOR_TYPE r_val = TO_ACCUMULATOR_TYPE(BLOCK_READN(INPUT4_TYPE, 1, r_rows[n], k));
            unroll_for (uint i = 0; i < TILE_B; ++i) {
                acc[i][n] = mad(h_vals[i], r_val, acc[i][n]);
            }
        }
    }

    ACCUMULATOR_TYPE sum_f = ACCUMULATOR_VAL_ZERO;
    ACCUMULATOR_TYPE sum_i = ACCUMULATOR_VAL_ZERO;
    ACCUMULATOR_TYPE sum_z = ACCUMULATOR_VAL_ZERO;
    ACCUMULATOR_TYPE sum_o = ACCUMULATOR_VAL_ZERO;
    unroll_for (uint i = 0; i < TILE_B; ++i) {
        unroll_for (uint j = 0; j < HIDDEN_TILE; ++j) {
            const bool own = lane == i * HIDDEN_TILE + j;
            const ACCUMULATOR_TYPE f = sub_group_reduce_add(acc[i][0 * HIDDEN_TILE + j]);
            const ACCUMULATOR_TYPE in = sub_group_reduce_add(acc[i][1 * HIDDEN_TILE + j]);
            const ACCUMULATOR_TYPE z = sub_group_reduce_add(acc[i][2 * HIDDEN_TILE + j]);
            const ACCUMULATOR_TYPE o = sub_group_reduce_add(acc[i][3 * HIDDEN_TILE + j]);
            sum_f = own ? f : sum_f;
            sum_i = own ? in : sum_i;
            sum_z = own ? z : sum_z;
            sum_o = own ? o : sum_o;
        }
    }

    const uint b = b0 + lane / HIDDEN_TILE;
    const uint h = h0 + lane % HIDDEN_TILE;
    if (lane >= TILE_B * HIDDEN_TILE || b >= BATCH) {
        return;
    }

    const uint seq_length = FUNC_CALL(get_seq_length)(sequence_lengths, b);
    const uint state_idx = b * HIDDEN_SIZE + h;
    if (step >= seq_length) {
        // Time steps past the sequence length produce zeros, and so do the final states of an empty sequence.
        hidden_history[(b * SEQ_LEN + step) * HIDDEN_SIZE + h] = OUTPUT_VAL_ZERO;
        if (step == 0) {
            hidden_state[state_idx] = OUTPUT1_VAL_ZERO;
            last_cell_state[state_idx] = OUTPUT2_VAL_ZERO;
        }
        return;
    }

#if DIRECTION_REVERSE
    const uint t = seq_length - 1 - step;
#else
    const uint t = step;
#endif
    const __global ACCUMULATOR_TYPE* x_gates = gates + (b * SEQ_LEN + t) * GATES_SIZE + h;
    const ACCUMULATOR_TYPE f = FUNC_CALL(sigmoid)(sum_f + x_gates[GATE_OFFSET_F]);
    const ACCUMULATOR_TYPE in = FUNC_CALL(sigmoid)(sum_i + x_gates[GATE_OFFSET_I]);
    const ACCUMULATOR_TYPE z = tanh(sum_z + x_gates[GATE_OFFSET_Z]);
    const ACCUMULATOR_TYPE o = FUNC_CALL(sigmoid)(sum_o + x_gates[GATE_OFFSET_O]);

    const ACCUMULATOR_TYPE c_prev = step == 0 ? TO_ACCUMULATOR_TYPE(initial_cell_state[state_idx]) : cell_state[state_idx];
    const ACCUMULATOR_TYPE c = mad(f, c_prev, in * z);
    const ACCUMULATOR_TYPE h_new = o * tanh(c);

    cell_state[state_idx] = c;
    hidden_history[(b * SEQ_LEN + t) * HIDDEN_SIZE + h] = TO_OUTPUT_TYPE(h_new);
    hidden_state[state_idx] = TO_OUTPUT1_TYPE(h_new);
    last_cell_state[state_idx] = TO_OUTPUT2_TYPE(c);
}

#undef HIDDEN_TILE
#undef GATE_ROWS

#endif  // LSTM_RECURRENCE

#undef ACC_VEC_TYPE
#undef TO_ACC_VEC_TYPE
