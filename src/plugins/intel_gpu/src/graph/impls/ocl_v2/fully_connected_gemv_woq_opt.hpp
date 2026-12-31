// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>

#include "fully_connected_inst.h"
#include "registry/implementation_manager.hpp"

namespace ov::intel_gpu::ocl {

// Zero-reorder plain-[N, K] M=1 weight-only quantized GEMV implementation for discrete Xe3p.
// Shares the exact weights, decompression scale, and decompression zero-point formats with oneDNN
// so dynamic M>1 prefill uses oneDNN XMX and M=1 decode switches to `gemm_gemv_woq_opt` with zero
// weight reorder and zero extra VRAM.
struct FullyConnectedGemvWoqOpt : public cldnn::ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("gemm_gemv_woq_opt")

    explicit FullyConnectedGemvWoqOpt(cldnn::shape_types shape_type, cldnn::ValidateFunc vf = nullptr)
        : cldnn::ImplementationManager(cldnn::impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> create_impl(const cldnn::program_node& node, const cldnn::kernel_impl_params& params) const override;
    [[nodiscard]] std::unique_ptr<cldnn::primitive_impl> create_impl(const cldnn::kernel_impl_params& params) const override;
    [[nodiscard]] bool validate_impl(const cldnn::program_node& node) const override;
    [[nodiscard]] bool support_shapes(const cldnn::kernel_impl_params& params) const override;
    [[nodiscard]] cldnn::in_out_fmts_t query_formats(const cldnn::program_node& node) const override;

    static bool is_enabled(const cldnn::device_info& info, bool is_forced = false);
    static bool is_forced_node(const cldnn::ExecutionConfig& config, const cldnn::primitive_id& id, bool* forced_other_ocl = nullptr);
    static bool accepts_post_op_fusion(cldnn::program_node& node);
    // True if the kernel can execute these shapes without input or output padding.
    static bool accepts_params(const cldnn::kernel_impl_params& params);
};

}  // namespace ov::intel_gpu::ocl
