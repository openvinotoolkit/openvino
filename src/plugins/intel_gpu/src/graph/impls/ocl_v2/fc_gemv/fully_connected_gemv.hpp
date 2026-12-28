// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

// FullyConnected with u8 / i8 / u4 / i4 compressed weights for few rows of f16 activations (M <= fc_gemv_max_rows, at most
// 16) on Intel discrete GPUs of Xe2 or later (DPAS): fully_connected_gemv.cl. Asymmetric (u8 / i8 / u4 / i4 / f16 zero
// point tensor, or a scalar) and symmetric weights; f16 / f32 per-channel scales or groups of a multiple of 32 along K;
// optional bias; f16 / f32 output. Fused activations, eltwise sum / prod / sub / div, quantize and precision reorders run
// through the fused ops jit on a 2D / 3D output, with outer inputs that line up with the output and are not f32 constants.
//
// The manager is registered for dynamic shapes after oneDNN, which keeps the preferred impl type (and so the fusions and
// formats) of the FC. oneDNN has no dynamic FC impl, so the GEMV becomes the shape-agnostic impl and serves every M up to
// the limit (support_shapes); larger M (prefill) falls through to the static oneDNN impls. A forced OCL impl type skips
// validate_impl: create_impl then hands FCs the GEMV rejects, or that are forced to another OCL kernel, to the stock OCL FC.
struct FullyConnectedGemv : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::fully_connected::gemv")
    explicit FullyConnectedGemv(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override;
    [[nodiscard]] bool support_shapes(const RuntimeParams& params) const override;

    // No preference, like the legacy OCL FC: the kernels take the plain bfyx layouts validate_impl checks for.
    [[nodiscard]] in_out_fmts_t query_formats(const program_node& node) const override {
        return {};
    }
};

}  // namespace ov::intel_gpu::ocl
