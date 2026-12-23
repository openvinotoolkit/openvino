// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "program_node.h"
#include "registry/implementation_manager.hpp"
#include "vl_sdpa_inst.h"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

// A packed VLSDPA on the sdpa_ocl PA PREFILL kernel, through the paged-attention view of make_vl_sdpa_pa_view(). It is
// registered ahead of the CM impl, which keeps what this one refuses.
struct VLSDPAOcl : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::vl_sdpa::sdpa_ocl")
    explicit VLSDPAOcl(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] in_out_fmts_t query_formats(const program_node& node) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override;

    // sdpa_ocl serves the op: the sdpa_ocl lane with enable_sdpa_micro on, f16 or bf16 Q/K/V and output of one type, i32
    // cu_seqlens, a paged-attention view (make_vl_sdpa_pa_view()) and SDPAOclGenerator::supported() on it.
    [[nodiscard]] static bool supported(const kernel_impl_params& params);
};

}  // namespace ov::intel_gpu::ocl
