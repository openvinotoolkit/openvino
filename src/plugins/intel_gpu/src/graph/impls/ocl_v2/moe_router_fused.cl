// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "include/batch_headers/common.cl"

// The routing logits can be a padded view, e.g. an in-place crop of a horizontally fused FC output,
// so they are addressed with the input offset and pitches. Input: [tokens, experts] or [batch, seq, experts].
inline size_t FUNC(get_input_index)(OPTIONAL_SHAPE_INFO_ARG size_t token, size_t expert) {
#if INPUT0_DIMS == 2
    return INPUT0_OFFSET + token * INPUT0_BATCH_PITCH + expert * INPUT0_FEATURE_PITCH;
#else
    return INPUT0_OFFSET + (token / INPUT0_FEATURE_NUM) * INPUT0_BATCH_PITCH + (token % INPUT0_FEATURE_NUM) * INPUT0_FEATURE_PITCH +
           (expert / INPUT0_SIZE_X) * INPUT0_Y_PITCH + (expert % INPUT0_SIZE_X) * INPUT0_X_PITCH;
#endif
}

#if defined(USE_SUBGROUP_TOPK) && USE_SUBGROUP_TOPK

#    define ITEMS_PER_LANE ((VALUE_NUM + SUBGROUP_SIZE - 1) / SUBGROUP_SIZE)
#    define ACTUAL_TOPK    ((TOP_K < VALUE_NUM) ? TOP_K : VALUE_NUM)
#    if ACTUAL_TOPK <= 8
#        define ROUTER_TOPK_LOOP unroll_for
#    else
#        define ROUTER_TOPK_LOOP for
#    endif

#    if SOFTMAX_TOPK_ENABLE

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE)))
KERNEL(softmax_topk)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global MOE_DTYPE* input,  // [input_batch, VALUE_NUM]
    __global uint* output_index,      // [input_batch, TOP_K]
    __global MOE_DTYPE* output,       // [input_batch, TOP_K]
    const uint token_num,
    const int in_offset,
    const int batch_pitch
) {
    // gws [SUBGROUP_SIZE, padded_tokens], lws [SUBGROUP_SIZE, tokens_per_wg]
    const uint batch = (uint)get_global_id(1);
    if (batch >= token_num) {
        return;
    }
    const uint lid = get_sub_group_local_id();
    const __global MOE_DTYPE* row_ptr =
        (batch_pitch >= 0) ? (input + (size_t)in_offset + (size_t)batch * (size_t)batch_pitch) : input;

    float vals[ITEMS_PER_LANE];
    bool taken[ITEMS_PER_LANE];  // -inf is a valid score, so removed entries are tracked here
    unroll_for (uint m = 0; m < ITEMS_PER_LANE; ++m) {
        const uint expert = lid + m * SUBGROUP_SIZE;
        taken[m] = expert >= VALUE_NUM;
        if (expert < VALUE_NUM) {
            vals[m] = (batch_pitch >= 0)
                          ? (float)row_ptr[expert]
                          : (float)input[FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR batch, expert)];
        } else {
            vals[m] = -INFINITY;
        }
    }

    float my_top_val = 0.0f;
    uint my_top_idx = 0u;
    float max_v = 0.0f;

    ROUTER_TOPK_LOOP (uint k = 0; k < ACTUAL_TOPK; ++k) {
        float best_val = -INFINITY;
        uint best_idx = 0xFFFFFFFFu;
        unroll_for (uint m = 0; m < ITEMS_PER_LANE; ++m) {
            const float v = vals[m];
            if (!taken[m] && (best_idx == 0xFFFFFFFFu || v > best_val)) {
                best_val = v;
                best_idx = lid + m * SUBGROUP_SIZE;
            }
        }

        const float win_val = sub_group_reduce_max(best_val);
        const uint candidate_idx = (best_val == win_val) ? best_idx : 0xFFFFFFFFu;
        const uint win_idx = sub_group_reduce_min(candidate_idx);

        if (k == 0u) {
            max_v = win_val;
        }
        if (lid == k) {
            my_top_val = win_val;
            my_top_idx = win_idx;
        }

        unroll_for (uint m = 0; m < ITEMS_PER_LANE; ++m) {
            if (lid + m * SUBGROUP_SIZE == win_idx) {
                taken[m] = true;
            }
        }
    }

    float exp_val = 0.0f;
    if (lid < ACTUAL_TOPK) {
        exp_val = (lid == 0u) ? 1.0f : exp(my_top_val - max_v);
    }
    const float softmax_total = sub_group_reduce_add(exp_val);

    if (lid < ACTUAL_TOPK) {
        output[(size_t)batch * TOP_K + lid] = (MOE_DTYPE)(exp_val / softmax_total);
        output_index[(size_t)batch * TOP_K + lid] = my_top_idx;
    } else if (lid < TOP_K) {
        output[(size_t)batch * TOP_K + lid] = (MOE_DTYPE)0.0f;
        output_index[(size_t)batch * TOP_K + lid] = 0u;
    }
}

#    elif SIGMOID_BIAS_TOPK_ENABLE

__attribute__((intel_reqd_sub_group_size(SUBGROUP_SIZE)))
KERNEL(sigmoid_bias_topk)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global MOE_DTYPE* input,    // routing logits [input_batch, num_experts]
    const __global MOE_DTYPE* bias,     // routing bias [1, num_experts] or [num_experts]
    const __global MOE_DTYPE* eps_ptr,  // routing epsilon scalar [1]
    __global uint* output_index,        // [input_batch, TOP_K]
    __global MOE_DTYPE* output,         // [input_batch, TOP_K]
    const uint token_num,
    const int in_offset,
    const int batch_pitch
) {
    // gws [SUBGROUP_SIZE, padded_tokens], lws [SUBGROUP_SIZE, tokens_per_wg]
    const uint batch = (uint)get_global_id(1);
    if (batch >= token_num) {
        return;
    }
    const uint lid = get_sub_group_local_id();
    const __global MOE_DTYPE* row_ptr =
        (batch_pitch >= 0) ? (input + (size_t)in_offset + (size_t)batch * (size_t)batch_pitch) : input;

    float sel_vals[ITEMS_PER_LANE];
    bool taken[ITEMS_PER_LANE];  // -inf is a valid score, so removed entries are tracked here
    float raw_sig[ITEMS_PER_LANE];
    unroll_for (uint m = 0; m < ITEMS_PER_LANE; ++m) {
        const uint expert = lid + m * SUBGROUP_SIZE;
        taken[m] = expert >= VALUE_NUM;
        if (expert < VALUE_NUM) {
            const MOE_DTYPE in_value =
                (batch_pitch >= 0) ? row_ptr[expert]
                                   : input[FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR batch, expert)];
            const float sig_val = 1.0f / (1.0f + exp(-(float)in_value));
            const float sel_val = sig_val + (float)bias[expert];
            raw_sig[m] = sig_val;
            sel_vals[m] = sel_val;
        } else {
            raw_sig[m] = 0.0f;
            sel_vals[m] = -INFINITY;
        }
    }

    float my_top_sig = 0.0f;
    uint my_top_idx = 0u;

    ROUTER_TOPK_LOOP (uint k = 0; k < ACTUAL_TOPK; ++k) {
        float best_val = -INFINITY;
        uint best_idx = 0xFFFFFFFFu;
        unroll_for (uint m = 0; m < ITEMS_PER_LANE; ++m) {
            const float v = sel_vals[m];
            if (!taken[m] && (best_idx == 0xFFFFFFFFu || v > best_val)) {
                best_val = v;
                best_idx = lid + m * SUBGROUP_SIZE;
            }
        }

        const float win_val = sub_group_reduce_max(best_val);
        const uint candidate_idx = (best_val == win_val) ? best_idx : 0xFFFFFFFFu;
        const uint win_idx = sub_group_reduce_min(candidate_idx);

        float owner_sig = 0.0f;
        unroll_for (uint m = 0; m < ITEMS_PER_LANE; ++m) {
            if (lid + m * SUBGROUP_SIZE == win_idx) {
                owner_sig = raw_sig[m];
                taken[m] = true;
            }
        }
        const float win_sig = sub_group_broadcast(owner_sig, win_idx & (SUBGROUP_SIZE - 1));

        if (lid == k) {
            my_top_sig = win_sig;
            my_top_idx = win_idx;
        }
    }

    const float sum_weights = sub_group_reduce_add(my_top_sig) + (float)eps_ptr[0];

    if (lid < ACTUAL_TOPK) {
        output[(size_t)batch * TOP_K + lid] = (MOE_DTYPE)(my_top_sig / sum_weights);
        output_index[(size_t)batch * TOP_K + lid] = my_top_idx;
    } else if (lid < TOP_K) {
        output[(size_t)batch * TOP_K + lid] = (MOE_DTYPE)0.0f;
        output_index[(size_t)batch * TOP_K + lid] = 0u;
    }
}

#    endif

#    undef ROUTER_TOPK_LOOP
#    undef ACTUAL_TOPK
#    undef ITEMS_PER_LANE

#else

#if SOFTMAX_TOPK_ENABLE

KERNEL(softmax_topk)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global MOE_DTYPE* input, // [input_batch, sort_in_num]
    __global uint* output_index, // [input_batch, TOP_K]
    __global MOE_DTYPE* output // [input_batch, TOP_K]
) {
    // gws [batch, sort_in_num]
    const uint batch = (uint)get_global_id(0);
    const uint sort_index = (uint)get_global_id(1);
    const uint sort_cnt = (uint)get_global_size(1);

    input += FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR batch, sort_index);

    uint sort_position = 0;

    __local MOE_DTYPE local_input[VALUE_NUM];
    __local MOE_DTYPE local_output[TOP_K];
    __local uint local_index[TOP_K];

    // A sub-group block read would read SIMD-width elements and overrun the buffer when sort_cnt < SIMD.
    MOE_DTYPE in_value = input[0];
    local_input[sort_index] = in_value;
    barrier(CLK_LOCAL_MEM_FENCE);

    __attribute__((opencl_unroll_hint(8)))
    for(uint i = 0; i < sort_index; i++) {
        MOE_DTYPE value = local_input[i];
        if(value >= in_value) {
            sort_position++;
        }
    }

    __attribute__((opencl_unroll_hint(8)))
    for(uint i = sort_index; i < sort_cnt; i++) {
        MOE_DTYPE value = local_input[i];
        if(value > in_value) {
            sort_position++;
        }
    }
    if (sort_position < TOP_K) {
        local_output[sort_position] = in_value;
        local_index[sort_position] = sort_index;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if(sort_position == 0) {
        float softmax_total = 1.0;
        MOE_DTYPE max_v = local_output[0];
        local_output[0] = 1;
        for(uint i = 1; i < TOP_K; i++) {
            local_output[i] = native_exp(local_output[i] - max_v);
            softmax_total += local_output[i];
        }
        output_index += batch * TOP_K;
        output += batch * TOP_K;

        for(uint i = 0; i < TOP_K; i++) {
            output[i] = local_output[i]/softmax_total;
            output_index[i] = local_index[i];
        }
    }
}

#elif SIGMOID_BIAS_TOPK_ENABLE

KERNEL(sigmoid_bias_topk)(
    OPTIONAL_SHAPE_INFO_ARG
    const __global MOE_DTYPE* input,    // routing logits [input_batch, num_experts]
    const __global MOE_DTYPE* bias,     // routing bias [1, num_experts] or [num_experts]
    const __global MOE_DTYPE* eps_ptr,  // routing epsilon scalar [1]
    __global uint* output_index,        // [input_batch, TOP_K]
    __global MOE_DTYPE* output          // [input_batch, TOP_K]
) {
    // gws [batch, num_experts]
    const uint batch = (uint)get_global_id(0);
    const uint sort_index = (uint)get_global_id(1);
    const uint sort_cnt = (uint)get_global_size(1);  // num_experts

    input += FUNC_CALL(get_input_index)(OPTIONAL_SHAPE_INFO_TENSOR batch, sort_index);

    __local MOE_DTYPE local_sigmoid[VALUE_NUM];     // raw sigmoid values
    __local MOE_DTYPE local_selection[VALUE_NUM];   // sigmoid + bias (for sorting)
    __local MOE_DTYPE local_output[TOP_K];
    __local uint local_index[TOP_K];

    // Compute sigmoid
    MOE_DTYPE in_value = input[0];
    MOE_DTYPE sigmoid_val = (MOE_DTYPE)(1.0f / (1.0f + native_exp(-(float)in_value)));

    // Add bias for selection (determines which experts are chosen)
    MOE_DTYPE bias_val = bias[sort_index];
    MOE_DTYPE selection_val = sigmoid_val + bias_val;

    local_sigmoid[sort_index] = sigmoid_val;
    local_selection[sort_index] = selection_val;
    barrier(CLK_LOCAL_MEM_FENCE);

    // Sort by selection_val (sigmoid + bias) to find top-K
    uint sort_position = 0;
    uint actual_topk = (TOP_K < sort_cnt) ? TOP_K : sort_cnt;

    __attribute__((opencl_unroll_hint(8)))
    for(uint i = 0; i < sort_index; i++) {
        MOE_DTYPE value = local_selection[i];
        if(value >= selection_val) {
            sort_position++;
        }
    }

    __attribute__((opencl_unroll_hint(8)))
    for(uint i = sort_index; i < sort_cnt; i++) {
        MOE_DTYPE value = local_selection[i];
        if(value > selection_val) {
            sort_position++;
        }
    }

    // Store raw sigmoid values (NOT sigmoid+bias) for the top-K experts
    if (sort_position < actual_topk) {
        local_output[sort_position] = local_sigmoid[sort_index];
        local_index[sort_position] = sort_index;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Normalize: weights / (sum + eps)
    if(sort_position == 0) {
        float sum_weights = 0.0f;
        for(uint i = 0; i < actual_topk; i++) {
            sum_weights += (float)local_output[i];
        }
        sum_weights += (float)eps_ptr[0];  // epsilon to avoid division by zero

        output_index += batch * TOP_K;
        output += batch * TOP_K;

        for(uint i = 0; i < actual_topk; i++) {
            output[i] = (MOE_DTYPE)((float)local_output[i] / sum_weights);
            output_index[i] = local_index[i];
        }
        // Zero out remaining positions if TOP_K > actual_topk
        for(uint i = actual_topk; i < TOP_K; i++) {
            output[i] = (MOE_DTYPE)0.0f;
            output_index[i] = 0;
        }
    }
}

#endif

#endif  // USE_SUBGROUP_TOPK
