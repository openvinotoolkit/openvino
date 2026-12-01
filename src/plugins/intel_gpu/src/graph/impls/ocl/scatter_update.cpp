// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "scatter_update.hpp"
#include "scatter_update_inst.h"
#include "scatter_update/scatter_update_kernel_selector.h"
#include "scatter_update/scatter_update_kernel_ref.h"

namespace cldnn {
namespace ocl {
namespace {
kernel_selector::scatter_update_axis convert_axis(int64_t axis, size_t rank) {
    if (axis < 0) {
        axis += rank;
    }
    auto cldnn_axis = axis;
    if (axis >= 2) {
        auto spatial_axis = axis - 2;
        const size_t default_dims = 4; // Default and minimum number of dimensions is 4
        auto spatial_size = std::max(rank, default_dims) - 2;
        cldnn_axis = spatial_size - spatial_axis - 1 + 2;
    }

    switch (cldnn_axis) {
        case 0: return kernel_selector::scatter_update_axis::BATCH;
        case 1: return kernel_selector::scatter_update_axis::FEATURE;
        case 2: return kernel_selector::scatter_update_axis::X;
        case 3: return kernel_selector::scatter_update_axis::Y;
        case 4: return kernel_selector::scatter_update_axis::Z;
        case 5: return kernel_selector::scatter_update_axis::W;
        default: OPENVINO_ASSERT(false, "[GPU] Unsupported scatter update axis");
    }
    return kernel_selector::scatter_update_axis::X;
}
}  // namespace

struct scatter_update_impl : typed_primitive_impl_ocl<scatter_update> {
    using parent = typed_primitive_impl_ocl<scatter_update>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::scatter_update_kernel_selector;
    using kernel_params_t = kernel_selector::scatter_update_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::scatter_update_impl)

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<scatter_update_impl, kernel_params_t>(*this);
    }

    void load(BinaryInputBuffer& ib) override {
        parent::load(ib);
        if (is_dynamic() && !_kernel_data.kernelName.empty()) {
            auto& kernel_selector = kernel_selector_t::Instance();
            auto kernel_impl = kernel_selector.GetImplementation(_kernel_data.kernelName);
            kernel_impl->GetUpdateDispatchDataFunc(_kernel_data);
        }
    }

public:
    static kernel_params_t get_kernel_params(const kernel_impl_params& impl_param, bool is_shape_agnostic = false) {
        const auto& primitive = impl_param.typed_desc<scatter_update>();
        auto params = get_default_params<kernel_selector::scatter_update_params>(impl_param, is_shape_agnostic);

        params.axis = convert_axis(primitive->axis, impl_param.get_input_layout(0).get_rank());

        params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(1)));
        params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(2)));
        return params;
    }

    void update_dispatch_data(const kernel_impl_params& impl_param) override {
        // If model loaded from cache, params are not initialized, so we create a new object and reuse it in the future
        if (_kernel_data.params == nullptr) {
            _kernel_data.params = std::make_shared<kernel_params_t>(get_kernel_params(impl_param, true));
        }

        update_shapes(*_kernel_data.params, impl_param);
        (_kernel_data.update_dispatch_data_func)(*_kernel_data.params, _kernel_data);
    }

    using parent::set_arguments_impl;
    // UIA-2b-scatter: the copy stage (kernel 0) is skipped while the output aliases dep(0). The state lives in params.is_inplace (read by the dispatch
    // update function of the kernel selector) and is re-derived from the live binding on every set_arguments(), which every flip of the binding
    // requests. Kernel 0 always gets its arguments, so that a later flip back to the copying mode never runs it with stale ones.
    void set_arguments_impl(typed_primitive_inst<scatter_update>& instance) override {
        if (!scatter_nocopy::enabled(instance.get_node()) || _kernel_data.kernels.size() != 2 || _kernel_data.params == nullptr || is_cpu()) {
            parent::set_arguments_impl(instance);
            return;
        }
        auto& params = static_cast<kernel_params_t&>(*_kernel_data.params);
        auto& copy_kernel = _kernel_data.kernels[0];
        const bool want = scatter_nocopy::skip_copy(instance);
        params.is_inplace = false;
        const bool head_skip = kernel_selector::KernelData::SkipKernelExecution(static_cast<const kernel_selector::base_params&>(params));
        copy_kernel.skip_execution = head_skip;
        parent::set_arguments_impl(instance);
        params.is_inplace = want;
        copy_kernel.skip_execution = head_skip || want;
    }
};


std::unique_ptr<primitive_impl> ScatterUpdateImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<scatter_update>());
    return typed_primitive_impl_ocl<scatter_update>::create<scatter_update_impl>(static_cast<const scatter_update_node&>(node), params);
}

}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::scatter_update_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::scatter_update)
