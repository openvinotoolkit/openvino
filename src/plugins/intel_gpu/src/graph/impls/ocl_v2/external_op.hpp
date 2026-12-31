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

/// @brief Implementation of cldnn::external_op backed by a runtime extension kernel provider.
struct ExternalOpImpl : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::external_op")
    explicit ExternalOpImpl(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}

    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] in_out_fmts_t query_formats(const program_node& node) const override {
        std::vector<format::type> in_fmts;
        for (size_t i = 0; i < node.get_dependencies().size(); i++) {
            in_fmts.push_back(format::get_default_format(node.get_input_layout(i).get_rank()));
        }
        std::vector<format::type> out_fmts;
        for (size_t i = 0; i < node.get_outputs_count(); i++) {
            out_fmts.push_back(format::get_default_format(node.get_output_layout(i).get_rank()));
        }
        return {in_fmts, out_fmts};
    }

    [[nodiscard]] bool validate_impl(const program_node& node) const override;
};

}  // namespace ov::intel_gpu::ocl
