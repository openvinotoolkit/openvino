// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "primitive_base.hpp"

#include "deconvolution_inst.h"
#include "intel_gpu/plugin/common_utils.hpp"
#include "deconvolution/deconvolution_kernel_selector.h"
#include "deconvolution/deconvolution_kernel_base.h"

namespace cldnn {
namespace ocl {

struct deconvolution_impl : typed_primitive_impl_ocl<deconvolution> {
    using parent = typed_primitive_impl_ocl<deconvolution>;
    using parent::parent;
    using kernel_selector_t = kernel_selector::deconvolution_kernel_selector;
    using kernel_params_t = kernel_selector::deconvolution_params;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::deconvolution_impl)

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<deconvolution_impl, kernel_params_t>(*this);
    }

    void load(BinaryInputBuffer& ib) override {
        parent::load(ib);
        if (is_dynamic()) {
            auto& kernel_selector = kernel_selector_t::Instance();
            auto kernel_impl = kernel_selector.GetImplementation(_kernel_data.kernelName);
            kernel_impl->GetUpdateDispatchDataFunc(_kernel_data);
        }
    }

protected:
    kernel_arguments_data get_arguments(const typed_primitive_inst<deconvolution>& instance) const override {
        kernel_arguments_data args = parent::get_arguments(instance);

        args.weights = instance.weights_memory();
        args.bias = instance.bias_term() ? instance.bias_memory() : nullptr;

        return args;
    }

public:
    static kernel_params_t get_kernel_params(const kernel_impl_params& impl_param, bool is_shape_agnostic = false) {
        const auto& primitive = impl_param.typed_desc<deconvolution>();
        const auto& stride = primitive->stride;
        auto spatial_rank = impl_param.get_output_layout().get_spatial_rank();
        auto dilation = primitive->dilations;
        dilation.resize(spatial_rank, 1);

        const auto pad = deconvolution_inst::get_pads_begin(impl_param);
        const auto& groups = primitive->groups;

        auto params = get_weights_bias_default_params<kernel_selector::deconvolution_params>(impl_param, primitive->grouped_weights_shape, is_shape_agnostic);

        params.groups = groups;

        const auto weights_idx = 1 + 0;
        const auto& original_weights_layout = impl_param.input_layouts[weights_idx];
        const auto weights_layout = get_deconvolution_weights_layout(original_weights_layout, primitive->grouped_weights_shape);
        // 1D grouped weights were extended to 5D: describe them the same way to the kernel and to the weights reorder
        if (weights_layout.get_rank() != original_weights_layout.get_rank()) {
            params.weights = convert_weights_tensor(weights_layout, true);
        }

        uint32_t kx = static_cast<uint32_t>(weights_layout.spatial(0));
        uint32_t ky = static_cast<uint32_t>(weights_layout.spatial(1));
        uint32_t kz = static_cast<uint32_t>(weights_layout.spatial(2));

        params.filterSize = { kx, ky, kz };

        uint32_t pad_x, pad_y, pad_z;
        std::tie(pad_x, pad_y, pad_z) = ov::intel_gpu::get_xyz<ov::CoordinateDiff, uint32_t>(pad, 0);
        params.padding = {pad_x, pad_y, pad_z};

        uint32_t stride_x, stride_y, stride_z;
        std::tie(stride_x, stride_y, stride_z) = ov::intel_gpu::get_xyz<ov::Strides, uint32_t>(stride, 1);
        params.stride = {stride_x, stride_y, stride_z};

        uint32_t dilation_x, dilation_y, dilation_z;
        std::tie(dilation_x, dilation_y, dilation_z) = ov::intel_gpu::get_xyz<ov::Strides, uint32_t>(dilation, 1);
        params.dilation = {dilation_x, dilation_y, dilation_z};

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

attach_deconvolution_impl::attach_deconvolution_impl() {
    static auto types = {data_types::f16, data_types::f32, data_types::i8, data_types::u8};
    static auto formats = {
        format::bfyx,
        format::byxf,
        format::yxfb,

        format::b_fs_yx_fsv16,
        format::b_fs_yx_fsv32,
        format::bs_fs_yx_bsv16_fsv16,
        format::bs_fs_yx_bsv32_fsv32,
        format::bs_fs_yx_bsv32_fsv16,

        format::bfzyx,
        format::b_fs_zyx_fsv16,
        format::b_fs_zyx_fsv32,
        format::bs_fs_zyx_bsv16_fsv32,
        format::bs_fs_zyx_bsv16_fsv16,
        format::bs_fs_zyx_bsv32_fsv32,
        format::bs_fs_zyx_bsv32_fsv16,
    };

    implementation_map<deconvolution>::add(impl_types::ocl, typed_primitive_impl_ocl<deconvolution>::create<deconvolution_impl>, types, formats);

    static auto dyn_types = {data_types::f16, data_types::f32};
    static auto dyn_formats = {
        format::bfyx,
        format::b_fs_yx_fsv16,
    };

    // The runtime passes static params here only when the node has no shape-agnostic impl; a kernel built for them would be cached
    // as the dynamic impl and reused for other shapes. SAME_UPPER/SAME_LOWER pads, which depend on the runtime shapes, and dynamic
    // weights do not fit the shape-agnostic kernels either, which have the pads and the filter dims in the JIT. All of these keep
    // static impls; the node validator rejects the last two as well, but validators are skipped when an impl type is forced.
    auto create_shape_agnostic = [](const deconvolution_node& arg, const kernel_impl_params& impl_param) -> std::unique_ptr<primitive_impl> {
        const auto auto_pad = impl_param.typed_desc<deconvolution>()->auto_pad;
        if (!impl_param.is_dynamic() || auto_pad == ov::op::PadType::SAME_UPPER || auto_pad == ov::op::PadType::SAME_LOWER ||
            arg.weights().get_output_layout().is_dynamic()) {
            return nullptr;
        }
        return typed_primitive_impl_ocl<deconvolution>::create<deconvolution_impl>(arg, impl_param);
    };
    implementation_map<deconvolution>::add(impl_types::ocl, shape_types::dynamic_shape, create_shape_agnostic, dyn_types, dyn_formats);
}

}  // namespace detail
}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::deconvolution_impl)
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::deconvolution)
