// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/core/validation_util.hpp"
#include "primitive_base.hpp"
#include "swiglu/swiglu_kernel_ref.h"
#include "swiglu/swiglu_kernel_selector.h"
#include "swiglu_inst.h"

namespace cldnn {
namespace ocl {

struct swiglu_impl : typed_primitive_impl_ocl<swiglu> {
    using parent = typed_primitive_impl_ocl<swiglu>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::swiglu_kernel_selector;
    using kernel_params_t = kernel_selector::swiglu_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::swiglu_impl);

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<swiglu_impl, kernel_params_t>(*this);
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
        const auto& primitive = impl_param.typed_desc<swiglu>();
        auto params = get_default_params<kernel_selector::swiglu_params>(impl_param, is_shape_agnostic);

        // Fused op output tensors are snapshotted before padding passes, so refresh them with the live padded layouts.
        for (auto& fused_op : params.fused_ops) {
            if (fused_op.GetType() == kernel_selector::KernelType::DYNAMIC_QUANTIZE && fused_op.output_tensors.size() == impl_param.output_layouts.size()) {
                for (size_t i = 0U; i < impl_param.output_layouts.size(); ++i) {
                    fused_op.output_tensors[i] = convert_data_tensor(impl_param.get_output_layout(i));
                }
            }
        }

        auto rank = impl_param.get_input_layout(0).get_partial_shape().rank();
        params.axis = static_cast<int32_t>(ov::util::normalize(primitive->axis, rank.get_length()));
        params.glu_stride = static_cast<int32_t>(primitive->glu_stride);
        params.glu_type = primitive->glu_type;
        params.gate_idx = static_cast<int32_t>(primitive->gate_idx);
        params.clamp_min = primitive->clamp_min;
        params.clamp_max = primitive->clamp_max;
        params.swish_beta = primitive->swish_beta;
        params.up_add_val = primitive->up_add_val;
        params.scale_factor = primitive->scale_factor;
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
};

namespace detail {

attach_swiglu_impl::attach_swiglu_impl() {
    auto types = {data_types::f32,
                  data_types::f16,
                  data_types::bf16,
                  // Published by a fused symmetric int8 dynamic quantize.
                  data_types::i8};

    auto formats = {
        format::bfyx,
        format::bfzyx
    };

    implementation_map<swiglu>::add(impl_types::ocl,
                                    shape_types::any,
                                    typed_primitive_impl_ocl<swiglu>::create<swiglu_impl>,
                                    types,
                                    formats);
}

}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::swiglu_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::swiglu)
