// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
#include "rms_inst.h"
#include "rms/rms_kernel_selector.h"
#include "rms/rms_kernel_ref.h"

#include <algorithm>

namespace cldnn {
namespace ocl {

struct rms_impl : typed_primitive_impl_ocl<rms> {
    using parent = typed_primitive_impl_ocl<rms>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::rms_kernel_selector;
    using kernel_params_t = kernel_selector::rms_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::rms_impl);

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<rms_impl, kernel_params_t>(*this);
    }

    void load(BinaryInputBuffer& ib) override {
        parent::load(ib);
        if (is_dynamic() && !_kernel_data.kernelName.empty()) {
            auto& kernel_selector = kernel_selector_t::Instance();
            auto kernel_impl = kernel_selector.GetImplementation(_kernel_data.kernelName);
            kernel_impl->GetUpdateDispatchDataFunc(_kernel_data);
        }
    }

    static kernel_params_t get_kernel_params(const kernel_impl_params& impl_param, bool is_shape_agnostic = false) {
        const auto& primitive = impl_param.typed_desc<rms>();
        auto params = get_default_params<kernel_selector::rms_params>(impl_param, is_shape_agnostic);

        if (primitive->elementwise_affine) {
            params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(1)));
        }
        for (size_t i = 1; i < impl_param.output_layouts.size(); ++i) {
            params.outputs.push_back(convert_data_tensor(impl_param.get_output_layout(i)));
        }
        params.epsilon = primitive->epsilon;
        params.ov_input_rank = static_cast<int32_t>(impl_param.get_input_layout().get_partial_shape().size());
        params.elementwise_affine = primitive->elementwise_affine;
        params.axis = primitive->axis;
        params.unfused_output_dt = to_data_type(primitive->output_data_types[0].value_or(impl_param.get_input_layout(0).data_type));

        if (impl_param.has_fused_primitives()) {
            const auto dq_it = std::find_if(impl_param.fused_desc.begin(), impl_param.fused_desc.end(), [](const fused_primitive_desc& f) {
                return f.is_type<dynamic_quantize>();
            });
            if (dq_it != impl_param.fused_desc.end()) {
                params.unfused_output_dt = to_data_type(dq_it->input_layout.data_type);
                if (impl_param.prog != nullptr && impl_param.prog->has_node(primitive->id)) {
                    const auto& rms_node = impl_param.prog->get_node(primitive->id);
                    const auto& users = rms_node.get_users();
                    const bool all_users_fc = !users.empty() && std::all_of(users.begin(), users.end(), [](const program_node* u) {
                        return u->is_type<fully_connected>();
                    });
                    if (rms_node.is_dynamic() && all_users_fc) {
                        params.dq_skip_threshold = impl_param.prog->get_config().get_dynamic_quantization_threshold();
                    }
                }
            }
        }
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

    static kernel_impl_params static_canonicalize_shapes(const kernel_impl_params& impl_params) {
        return impl_params;
    }

    kernel_impl_params canonicalize_shapes(const kernel_impl_params& impl_params) const override {
        return static_canonicalize_shapes(impl_params);
    }
};

namespace detail {

attach_rms_impl::attach_rms_impl() {
    auto types = {
        data_types::f32,
        data_types::f16,
        data_types::bf16,
        data_types::i32,
        data_types::i8,
        data_types::f8e4m3,
        data_types::f8e5m2
    };

    // b_fs_yx_fsv16 / b_fs_zyx_fsv16: feature-axis only, static only; gated by Registry<rms> (registry/rms_impls.cpp)
    auto formats = {format::bfyx, format::bfzyx, format::b_fs_yx_fsv16, format::b_fs_zyx_fsv16};

    implementation_map<rms>::add(impl_types::ocl,
                                 shape_types::any,
                                 typed_primitive_impl_ocl<rms>::create<rms_impl>,
                                 types,
                                 formats);
}

}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::rms_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::rms)
