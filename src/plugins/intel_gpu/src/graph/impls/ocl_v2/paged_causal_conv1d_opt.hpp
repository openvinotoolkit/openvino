// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <array>
#include <cstdint>
#include <memory>
#include <utility>

#include "activation_inst.h"
#include "intel_gpu/runtime/layout.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "paged_causal_conv1d_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct Conv1DSeq0ScalarMeta {
    // Per-buffer usm_host scalar bypass bitmask (active only when sequences == 1):
    //   bit 0 (1):  subsequence_begins   -> seq0_token_begin, seq0_token_end
    //   bit 1 (2):  block_indices_begins -> seq0_blk_begin, seq0_blk_span
    //   bit 2 (4):  block_indices_begins + block_indices -> seq0_read_blk, seq0_write_blk
    //   bit 3 (8):  past_lens            -> seq0_past_len
    //   bit 4 (16): cache_interval       -> seq0_interval
    int32_t scalar_meta_mask = 0;
    int32_t seq0_token_begin = 0;
    int32_t seq0_token_end = 0;
    int32_t seq0_blk_begin = 0;
    int32_t seq0_blk_span = 0;
    int32_t seq0_past_len = 0;
    int32_t seq0_interval = 0;
    int32_t seq0_read_blk = -1;
    int32_t seq0_write_blk = -1;

    bool operator==(const Conv1DSeq0ScalarMeta& rhs) const {
        return scalar_meta_mask == rhs.scalar_meta_mask && seq0_token_begin == rhs.seq0_token_begin && seq0_token_end == rhs.seq0_token_end &&
               seq0_blk_begin == rhs.seq0_blk_begin && seq0_blk_span == rhs.seq0_blk_span && seq0_past_len == rhs.seq0_past_len &&
               seq0_interval == rhs.seq0_interval && seq0_read_blk == rhs.seq0_read_blk && seq0_write_blk == rhs.seq0_write_blk;
    }

    bool operator!=(const Conv1DSeq0ScalarMeta& rhs) const {
        return !(*this == rhs);
    }
};

// Pure per-buffer usm_host scalar metadata extractor (never dereferences usm_device/usm_shared/cl_mem).
// Order of the 5 metadata slots: SUBSEQUENCE_BEGINS, BLOCK_INDICES, BLOCK_INDICES_BEGINS, PAST_LENS, CACHE_INTERVAL.
Conv1DSeq0ScalarMeta extract_conv1d_seq0_meta(const std::array<cldnn::memory::ptr, 5>& meta_mems, const std::array<cldnn::layout, 5>& meta_layouts);

struct PagedCausalConv1DOpt : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::paged_causal_conv1d::opt")
    // Its kernels use no sub-group built-ins, so it also runs on a device without sub-groups.
    bool requires_sub_groups() const override {
        return false;
    }
    explicit PagedCausalConv1DOpt(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        assert(node.is_type<paged_causal_conv1d>());
        // The opt kernel uses the state window as the tap count; dilated convolutions fall back to the ref kernel.
        if (node.as<paged_causal_conv1d>().get_primitive()->dilation != 1) {
            return false;
        }

        if (node.has_fused_primitives()) {
            const auto& fused = node.get_fused_primitives();
            if (fused.size() != 1 || !fused[0].is_type<activation>() || fused[0].has_outer_dep()) {
                return false;
            }
        }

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

            if (i <= paged_causal_conv1d::CONV_BIAS) {
                if (!one_of(in_layout.data_type, supported_real_types)) {
                    return false;
                }
            } else if (in_layout.data_type != ov::element::i32) {
                return false;
            }
        }

        const auto& out_layout = node.get_output_layout(0);
        return one_of(out_layout.format, supported_fmts) && one_of(out_layout.data_type, supported_real_types);
    }
};

}  // namespace ov::intel_gpu::ocl
