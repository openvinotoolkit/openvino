// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "dsv4_inst.h"
#include "program_node.h"
#include "registry/implementation_manager.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned

namespace ov::intel_gpu::ocl {

struct DSV4Ref : public ImplementationManager {
    OV_GPU_PRIMITIVE_IMPL("ocl::dsv4::ref")
    bool requires_sub_groups() const override {
        return false;
    }
    explicit DSV4Ref(shape_types shape_type, ValidateFunc vf = nullptr) : ImplementationManager(impl_types::ocl, shape_type, std::move(vf)) {}
    [[nodiscard]] std::unique_ptr<primitive_impl> create_impl(const program_node& node, const RuntimeParams& params) const override;

    [[nodiscard]] bool validate_impl(const program_node& node) const override {
        assert(node.is_type<dsv4>());
        for (size_t i = 0; i < node.get_dependencies().size(); i++) {
            const auto& in = node.get_input_layout(i);
            const auto t = in.data_type;
            if (in.format != format::get_default_format(in.get_rank()) || (t != ov::element::f16 && t != ov::element::f32 && t != ov::element::i32))
                return false;
        }
        const auto kind = node.as<dsv4>().get_primitive()->kind;
        if (kind == dsv4::Kind::attend || kind == dsv4::Kind::paged_attend) {
            const auto& q = node.get_input_layout(0).get_partial_shape();
            if (q.rank().is_dynamic() || q[q.size() - 1].is_dynamic())
                return false;
        }
        return true;
    }
};

}  // namespace ov::intel_gpu::ocl
