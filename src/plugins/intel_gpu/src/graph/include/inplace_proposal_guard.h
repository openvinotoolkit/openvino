// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "inplace_contract.h"

namespace cldnn {

struct program_node;

struct inplace_proposal_guard {
    // Role guard G-R1 / G-R2 / G-R3: checks whether (node, port) can attach a view / skip / overwrite proposal.
    static bool can_propose_alias(const program_node& node,
                                  uint16_t port,
                                  const program_node& provider,
                                  uint16_t provider_port,
                                  alias_relation relation = alias_relation::view,
                                  offset_mode off = offset_mode::zero,
                                  bool allow_output_chain_view = false);

    // Registers or updates a view proposal (synchronizing node _exec_mode).
    static bool propose_view(program_node& node,
                             uint16_t port,
                             int32_t dep_idx,
                             binding_certainty certainty,
                             offset_mode off,
                             int64_t static_byte_offset = 0,
                             exec_mode mode = exec_mode::noop_skip);

    // Registers Concat predecessor slots (MUST_SUBREGION or MAY_SUBREGION), recording each predecessor's original share_buffer state.
    static bool propose_concat_slots(program_node& concat, binding_certainty certainty);

    // Revokes Concat in-place optimization.
    // restore_original: restores predecessor share_buffer(orig), clears concat_axis _dynamic_dims_mask, and resets pred port spec.
    // keep_preds_off_pool: resets concat exec_mode and pred port spec, keeping predecessor share_buffer(false), padding, and dyn mask (N-15).
    enum class revoke_share_policy : uint8_t { restore_original, keep_preds_off_pool };
    static void revoke_concat_inplace(program_node& concat,
                                      revoke_share_policy policy = revoke_share_policy::restore_original);

    // Runtime-skippable forward constraint check + view registration (governed by relaxed G-R3).
    static bool propose_conditional_skip_view(program_node& node, uint16_t port, int32_t dep_idx = 0);

    // Registers an in-place overwrite proposal (oneDNN sum / binary_mul_inplace, lora+fused_ops, Scatter*, stateless_kv).
    static bool propose_overwrite(program_node& node,
                                  uint16_t port,
                                  int32_t dep_idx,
                                  binding_certainty certainty,
                                  alias_relation relation = alias_relation::overwrite_optional,
                                  exec_mode mode = exec_mode::run_kernel,
                                  bool allow_empty_noop_view = false);
};

}  // namespace cldnn
