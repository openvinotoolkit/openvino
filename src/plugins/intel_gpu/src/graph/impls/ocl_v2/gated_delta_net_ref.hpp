// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "gated_delta_net_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct GatedDeltaNetRef : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::gated_delta_net::ref")
    explicit GatedDeltaNetRef(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        assert(node.is_type<gated_delta_net>());
        if (node.as<gated_delta_net>().get_primitive()->input_size() != 6) {
            return false;
        }
        static constexpr std::array supported_fmts = {
            format::bfyx,
        };

        static constexpr std::array supported_types = {
            ov::element::f16,
            ov::element::f32,
        };

        for (size_t i = 0; i < node.get_dependencies().size(); i++) {
            const auto& in_layout = node.get_input_layout(i);
            if (!one_of(in_layout.format, supported_fmts) || !one_of(in_layout.data_type, supported_types)) {
                return false;
            }
        }

        const auto& out_layout = node.get_output_layout(0);
        return one_of(out_layout.format, supported_fmts) && one_of(out_layout.data_type, supported_types);
    }
};

struct GatedDeltaNetReplayImplManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::gated_delta_net::replay")
    explicit GatedDeltaNetReplayImplManager(shape_types shape_type) : ImplementationManager(impl_types::ocl, shape_type) {}

    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;
    [[nodiscard]] bool validate_impl(const program_node& node) const override;
};

}  // namespace ov::intel_gpu::ocl
