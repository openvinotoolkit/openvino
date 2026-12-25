// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

// SageAttention SDPA implementation (INT8 Q*K^T on DPAS with per-token scales and K centering,
// FP16/BF16 P*V with FP32 accumulation, hardware/shape-class static dispatch).
// Opt-in via ov::intel_gpu::hint::enable_sage_attention (GPU_ENABLE_SAGE_ATTENTION=YES).
struct SDPASage : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::sdpa::sage")
    explicit SDPASage(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override;
};

}  // namespace ov::intel_gpu::ocl
