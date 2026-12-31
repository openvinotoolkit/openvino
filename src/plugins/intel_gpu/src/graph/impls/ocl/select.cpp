// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "select_inst.h"
#include "select/select_kernel_selector.h"
#include "select/select_kernel_base.h"

namespace cldnn {
namespace ocl {

struct select_impl : typed_primitive_impl_ocl<select> {
    using parent = typed_primitive_impl_ocl<select>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::select_kernel_selector;
    using kernel_params_t = kernel_selector::select_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::select_impl)

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<select_impl, kernel_params_t>(*this);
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
        auto params = get_default_params<kernel_selector::select_params>(impl_param, is_shape_agnostic);

        // The inputs of fused primitives follow the select inputs and are passed through params.fused_ops.
        for (size_t i = 1; i < impl_param.desc->input_size(); ++i) {
            params.inputs.push_back(convert_data_tensor(impl_param.get_input_layout(i)));
        }
        return params;
    }

    static kernel_impl_params static_canonicalize_shapes(const kernel_impl_params& impl_params) {
        auto updated_impl_params = canonicalize_fused_shapes(impl_params);

        auto& output_layout = updated_impl_params.output_layouts[0];
        auto out_pshape = output_layout.get_partial_shape();
        size_t target_rank = std::max<size_t>(4, out_pshape.size());

        for (auto& input_layout : updated_impl_params.input_layouts) {
            extend_layout_to_rank_from_begin(input_layout, target_rank);
        }
        extend_layout_to_rank_from_begin(output_layout, target_rank);

        return updated_impl_params;
    }

    static void extend_layout_to_rank_from_begin(layout& l, size_t target_rank) {
        const auto pshape = l.get_partial_shape();
        const size_t rank = pshape.size();
        l.set_partial_shape(extend_shape_to_rank_from_begin(pshape, target_rank));
        l.format = format::adjust_to_rank(l.format, target_rank);
        if (rank >= target_rank || (!l.data_padding && !l.data_padding.is_dynamic())) {
            return;
        }
        const size_t count = target_rank - rank;
        std::vector<ov::Dimension::value_type> pad_low(count, 0);
        std::vector<ov::Dimension::value_type> pad_up(count, 0);
        pad_low.insert(pad_low.end(), l.data_padding._lower_size.begin(), l.data_padding._lower_size.begin() + rank);
        pad_up.insert(pad_up.end(), l.data_padding._upper_size.begin(), l.data_padding._upper_size.begin() + rank);
        padding::DynamicDimsMask dynamic_dims;
        for (size_t i = 0; i < rank; ++i) {
            dynamic_dims[i + count] = l.data_padding._dynamic_dims_mask[i];
        }
        l.data_padding = padding(pad_low, pad_up, dynamic_dims);
    }

    kernel_impl_params canonicalize_shapes(const kernel_impl_params& impl_params) const override {
        return static_canonicalize_shapes(impl_params);
    }

    void update(primitive_inst& inst, const kernel_impl_params& impl_params) override {
        auto new_impl_params = canonicalize_shapes(impl_params);
        update_dispatch_data(new_impl_params);
        for (size_t i = 0; i < new_impl_params.input_layouts.size(); ++i) {
            new_impl_params.input_layouts[i].data_padding = impl_params.input_layouts[i].data_padding;
        }
        new_impl_params.output_layouts[0].data_padding = impl_params.output_layouts[0].data_padding;
        inst.update_shape_info_tensor(new_impl_params);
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

attach_select_impl::attach_select_impl() {
    auto types = {
        data_types::f32,
        data_types::f16,
        data_types::bf16,
        data_types::i32,
        data_types::i8,
        data_types::u8
    };

    auto static_formats = {
        format::bfyx,
        format::byxf,
        format::yxfb,
        format::bfzyx,
    };

    implementation_map<select>::add(impl_types::ocl,
                                    shape_types::static_shape,
                                    typed_primitive_impl_ocl<select>::create<select_impl>,
                                    types,
                                    static_formats);

    auto dyn_formats = {
        format::bfyx,
        format::byxf,
        format::bfzyx,
    };

    implementation_map<select>::add(impl_types::ocl,
                                     shape_types::dynamic_shape,
                                     typed_primitive_impl_ocl<select>::create<select_impl>,
                                     types,
                                     dyn_formats);
}

}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::select_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::select)
