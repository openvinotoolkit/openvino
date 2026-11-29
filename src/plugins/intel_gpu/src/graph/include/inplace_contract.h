// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "intel_gpu/runtime/internal_properties.hpp"

namespace cldnn {

struct program_node;

enum class exec_mode : uint8_t {
    run_kernel = 0,       // Executes impl normally (regular ops, oneDNN sum/mul, kv_cache in-place, non-empty Scatter*)
    noop_skip = 1,        // Always skips kernel (compile-time settled: static view, static optimized concat, all_users_are_shape_of)
    conditional_skip = 2  // Evaluated per round at runtime (dynamic skippable ops, dynamic concat, selective_ssm empty sequence, etc.)
};

enum class alias_relation : uint8_t {
    none = 0,
    view = 1,                 // Read-only reinterpretation (zero offset or static/dynamic padding offset)
    slice_write = 2,          // Writes dedicated sub-slot of parent buffer (concat pred slot, producer->mutable_data, kv_cache append)
    overwrite_mandatory = 3,  // Mandatory in-place overwrite (oneDNN sum/optimized_sum: failure to alias is a contract error)
    overwrite_optional = 4    // Optional in-place overwrite (oneDNN binary_mul_inplace, kv_cache, stateless_kv, lora+fused_ops, Scatter*)
};

enum class binding_certainty : uint8_t {
    own_storage = 0,  // Port is a physical allocation root (or regular node), calls allocate_output()
    must_alias = 1,   // Compile-time 100% aliased to provider, never calls allocate_output()
    may_alias = 2     // Per-round runtime choice between aliased_borrowed(provider) and own_storage
};

enum class offset_mode : uint8_t {
    zero = 0,
    layout_padding = 1,
    static_bytes = 2,
    runtime_dynamic = 3
};

// Four-valued provider anchor (replaces boolean provider_is_user)
enum class provider_anchor : uint8_t {
    none = 0,               // No provider (own_storage)
    input_dep = 1,          // Provider is upstream dependency get_dependency_with_port(edge_idx)
    downstream_holder = 2,  // Provider is downstream holder (static/dynamic Concat slot or static single-user producer -> mutable_data)
    self_output = 3         // Provider is another output port of the same node (e.g. stateless_kv port 1 -> self_output(0))
};

// Per-output-port compile-time contract attached to program_node and persisted in blob v4+.
struct port_binding_spec {
    binding_certainty certainty = binding_certainty::own_storage;
    alias_relation relation = alias_relation::none;
    offset_mode off_mode = offset_mode::zero;
    provider_anchor anchor = provider_anchor::none;
    int32_t edge_idx = -1;               // dep index when anchor == input_dep
    uint32_t holder_uid = 0;             // downstream holder uid when anchor == downstream_holder
    uint16_t provider_port = 0;          // provider output port (or source port when anchor == self_output)
    int64_t static_byte_offset = 0;      // metadata for Phase 4s Static Arena
    bool allow_empty_noop_view = false;  // UIA-2b: Scatter* keeps conditional_skip + view on 0-element rounds when vetoed

    // Unserialized compile-time pointer used before assign_missing_unique_ids() assigns non-zero holder_uid.
    const program_node* transient_holder = nullptr;

    constexpr bool is_own_storage() const noexcept {
        return certainty == binding_certainty::own_storage;
    }

    void reset_to_own_storage(bool keep_empty_noop_view = false) noexcept {
        const bool keep_empty = keep_empty_noop_view && allow_empty_noop_view;
        *this = port_binding_spec{};
        if (keep_empty) {
            allow_empty_noop_view = true;
        }
    }
};

enum class write_effect_kind : uint8_t {
    paged_cache_update = 0,    // paged_attention / pa_kv_reorder / paged_causal_conv1d / paged_gated_delta_net / paged_selective_ssm
    persistent_var_write = 1,  // assign writing variable
    aux_mutable_data_out = 2,  // 12 legacy secondary-output ops writing trailing mutable_data / loop num_iterations_id
    kv_scatter_in0 = 3         // kv_cache::scatter_update updating dep(0) in place
};

struct input_write_effect {
    size_t dep_index = 0;
    write_effect_kind kind = write_effect_kind::paged_cache_update;
    bool conditional = false;
};

// Unidirectional pass-through candidate for Condition identity branches and Loop 0-trip initial value pass-through.
struct borrow_source_ref {
    int32_t dep_idx = -1;
    uint16_t dep_port = 0;

    friend constexpr bool operator==(const borrow_source_ref& a, const borrow_source_ref& b) noexcept {
        return a.dep_idx == b.dep_idx && a.dep_port == b.dep_port;
    }
};

}  // namespace cldnn
