// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "registry/implementation_manager.hpp"
#include "intel_gpu/primitives/reorder.hpp"
#include "program_node.h"

#include <memory>
namespace cldnn {
namespace ocl {

struct ReorderImplementationManager : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::reorder")
    // kernel_selector filters each kernel by the device features it requires.
    bool requires_sub_groups() const override { return false; }
    ReorderImplementationManager(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, vf) {}

    std::unique_ptr<primitive_impl> create_impl(const program_node& node, const kernel_impl_params& params) const override;
    std::unique_ptr<primitive_impl> create_impl(const kernel_impl_params& params) const override;

    bool validate_impl(const program_node& node) const override {
        assert(node.is_type<reorder>());

        const auto& output_layout = node.get_output_layout(0);
        auto output_fmt = output_layout.format;
        return output_fmt != format::custom;
    }
};

}  // namespace ocl
}  // namespace cldnn
