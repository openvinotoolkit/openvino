// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <utility>

#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "paged_gated_delta_net_inst.h"
#include "paged_gated_delta_net_jit_utils.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct GdnSeq0ScalarMeta {
    // Per-buffer usm_host scalar bypass bitmask (active only when sequences == 1):
    //   bit 0 (1):  subsequence_begins   -> seq0_token_begin, seq0_token_end
    //   bit 1 (2):  block_indices_begins -> seq0_block_begin
    //   bit 2 (4):  block_indices_begins + block_indices -> seq0_init_block, seq0_next_block
    //   bit 3 (8):  past_lens            -> seq0_past_len
    //   bit 4 (16): cache_interval       -> seq0_interval
    int32_t scalar_meta_mask = 0;
    int32_t seq0_token_begin = 0;
    int32_t seq0_token_end = 0;
    int32_t seq0_block_begin = 0;
    int32_t seq0_past_len = 0;
    int32_t seq0_interval = 0;
    int32_t seq0_init_block = -1;
    int32_t seq0_next_block = -1;

    bool operator==(const GdnSeq0ScalarMeta& rhs) const {
        return scalar_meta_mask == rhs.scalar_meta_mask && seq0_token_begin == rhs.seq0_token_begin && seq0_token_end == rhs.seq0_token_end &&
               seq0_block_begin == rhs.seq0_block_begin && seq0_past_len == rhs.seq0_past_len && seq0_interval == rhs.seq0_interval &&
               seq0_init_block == rhs.seq0_init_block && seq0_next_block == rhs.seq0_next_block;
    }

    bool operator!=(const GdnSeq0ScalarMeta& rhs) const {
        return !(*this == rhs);
    }
};

// Pure per-buffer usm_host scalar metadata extractor (never dereferences usm_device/usm_shared/cl_mem).
// Order of the 5 metadata slots: SUBSEQUENCE_BEGINS, BLOCK_INDICES, BLOCK_INDICES_BEGINS, PAST_LENS, CACHE_INTERVAL.
GdnSeq0ScalarMeta extract_gdn_seq0_meta(const std::array<cldnn::memory::ptr, 5>& meta_mems, const std::array<cldnn::layout, 5>& meta_layouts);

struct PagedGatedDeltaNetBase : public ImplementationManager {
    explicit PagedGatedDeltaNetBase(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        assert(node.is_type<paged_gated_delta_net>());
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        static constexpr std::array supported_real_types = {
            ov::element::f16,
            ov::element::f32,
        };

        for (size_t i = 0; i < node.get_dependencies().size(); i++) {
            const auto& in_layout = node.get_input_layout(i);
            if (!one_of(in_layout.format, supported_fmts)) {
                return false;
            }

            if (i <= paged_gated_delta_net::BETA || i >= paged_gated_delta_net::GATE_BIAS) {
                if (!one_of(in_layout.data_type, supported_real_types)) {
                    return false;
                }
            } else if (in_layout.data_type != ov::element::i32) {
                return false;
            }
        }

        const auto& out_layout = node.get_output_layout(0);
        if (!one_of(out_layout.format, supported_fmts) || !one_of(out_layout.data_type, supported_real_types)) {
            return false;
        }
        const auto& q_shape = node.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const auto& v_shape = node.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
        if (q_shape.rank().is_dynamic() || v_shape.rank().is_dynamic() || q_shape.rank().get_length() < 3 || v_shape.rank().get_length() < 3 ||
            q_shape[2].is_dynamic() || v_shape[2].is_dynamic()) {
            return false;
        }
        return validate_internal(node);
    }

protected:
    virtual bool validate_internal(const program_node& node) const {
        return true;
    }
};

struct PagedGatedDeltaNetRef : public PagedGatedDeltaNetBase {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_gated_delta_net::ref")
    explicit PagedGatedDeltaNetRef(shape_types shape_type, ValidateFunc vf = nullptr) : PagedGatedDeltaNetBase(shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
};

struct PagedGatedDeltaNetOpt : public PagedGatedDeltaNetBase {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_gated_delta_net::opt")
    explicit PagedGatedDeltaNetOpt(shape_types shape_type, ValidateFunc vf = nullptr) : PagedGatedDeltaNetBase(shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

protected:
    bool validate_internal(const program_node& node) const override {
        const auto& q_shape = node.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const auto& v_shape = node.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();

        const auto k_head_dims = q_shape[2].get_length();
        const auto v_head_dims = v_shape[2].get_length();
        if ((k_head_dims % 16) != 0 || (v_head_dims % 16) != 0) {
            return false;
        }

        // The opt kernel puts the k axis (d-on-lanes) or the v axis
        // (d_v-on-lanes) on the lanes, so the subgroup width has to divide
        // k_head_dims and fit in v_head_dims. Shapes it cannot tile fall through
        // to the ref path, which has no such requirement.
        const auto& device_info = node.get_program().get_engine().get_device_info();
        const auto subgroup_size = static_cast<int64_t>(paged_gated_delta_net_jit::get_subgroup_size(device_info.arch));
        return (k_head_dims % subgroup_size) == 0 && v_head_dims >= subgroup_size;
    }
};

}  // namespace ov::intel_gpu::ocl
