// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "dynamic_quantize_inst.h"
#include "fully_connected_inst.h"
#include "intel_gpu/op/fc_weights_layout.hpp"
#include "reshape_inst.h"
#include "rms_inst.h"
#include "shape_of_inst.h"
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
        if (primitive->has_residual_input) {
            const size_t residual_idx = primitive->elementwise_affine ? 2 : 1;
            params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(residual_idx)));
        }
        for (size_t i = 1; i < impl_param.output_layouts.size(); ++i) {
            params.outputs.push_back(convert_data_tensor(impl_param.get_output_layout(i)));
        }
        params.epsilon = primitive->epsilon;
        params.ov_input_rank = static_cast<int32_t>(impl_param.get_input_layout().get_partial_shape().size());
        params.elementwise_affine = primitive->elementwise_affine;
        params.has_residual_input = primitive->has_residual_input;
        params.emit_residual_sum = primitive->emit_residual_sum;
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
                    const auto& input_shape = rms_node.get_input_layout(0).get_partial_shape();
                    const size_t data_size =
                        input_shape.rank().is_static() && input_shape.size() > 0 && input_shape.rbegin()->is_static()
                            ? static_cast<size_t>(input_shape.rbegin()->get_length())
                            : 0;
                    bool has_normalized_user = false;
                    bool all_normalized_users_fc = true;
                    size_t rows_per_token = 1;
                    bool rows_per_token_set = false;
                    for (const auto* user : rms_node.get_users()) {
                        if (user->is_type<shape_of>()) {
                            continue;
                        }
                        bool consumes_normalized_output = false;
                        for (const auto& dependency : user->get_dependencies()) {
                            if (dependency.first == &rms_node && dependency.second == 0) {
                                consumes_normalized_output = true;
                                break;
                            }
                        }
                        if (!consumes_normalized_output) {
                            continue;
                        }
                        has_normalized_user = true;
                        size_t user_rows_per_token = 1;
                        if (user->is_type<fully_connected>()) {
                            user_rows_per_token = 1;
                        } else if (user->is_type<reshape>() && user->get_users().size() == 1 &&
                                   user->get_users().front()->is_type<fully_connected>()) {
                            const auto& fc_node = user->get_users().front()->as<fully_connected>();
                            size_t fc_input_width = 0;
                            const auto& fc_input_shape = fc_node.get_input_layout(0).get_partial_shape();
                            if (fc_input_shape.rank().is_static() && fc_input_shape.size() >= 2 &&
                                fc_input_shape.rbegin()->is_static()) {
                                fc_input_width = static_cast<size_t>(fc_input_shape.rbegin()->get_length());
                            } else if (fc_node.get_dependencies().size() > 1) {
                                const auto weight_width = ov::intel_gpu::op::fc_weight_dims(
                                    fc_node.get_input_layout(1).get_partial_shape(),
                                    fc_node.get_primitive()->weights_layout).K;
                                if (weight_width.is_static()) {
                                    fc_input_width = static_cast<size_t>(weight_width.get_length());
                                }
                            }
                            if (data_size > 0 && fc_input_width > data_size && fc_input_width % data_size == 0) {
                                user_rows_per_token = fc_input_width / data_size;
                            }
                        } else {
                            all_normalized_users_fc = false;
                            break;
                        }
                        if (!rows_per_token_set) {
                            rows_per_token = user_rows_per_token;
                            rows_per_token_set = true;
                        } else if (rows_per_token != user_rows_per_token) {
                            all_normalized_users_fc = false;
                            break;
                        }
                    }
                    if (rms_node.is_dynamic() && has_normalized_user && all_normalized_users_fc) {
                        params.dq_skip_threshold =
                            impl_param.prog->get_config().get_dynamic_quantization_threshold() * rows_per_token;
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
