// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reduce_onednn.hpp"
#include "reduce_inst.h"
#include "primitive_onednn_base.h"
#include "registry/implementation_manager.hpp"

#include <oneapi/dnnl/dnnl.hpp>

#include <algorithm>
#include <memory>
#include <utility>
namespace cldnn {
namespace onednn {

static void reorder_unreduced_axis_no_fusion(const kernel_impl_params& impl_params, const cldnn::layout& input_layout, cldnn::layout& output_layout, std::vector<int64_t> axes) {
    if (impl_params.get_program().is_new_shape_infer()) {
        if (output_layout.get_partial_shape().size() < input_layout.get_partial_shape().size()) {
            output_layout.format = format::adjust_to_rank(output_layout.format, input_layout.get_partial_shape().size());
            auto new_p_shape = input_layout.get_partial_shape();
            for (auto axis : axes) {
                new_p_shape[axis] = 1;
            }
            output_layout.set_partial_shape(new_p_shape);
        }
    } else {
        auto in_dims = input_layout.get_tensor().sizes();
        auto num_dims = input_layout.format.dimension();
        auto num_spatial = format::spatial_num(input_layout.format);
        size_t num_others = num_dims - num_spatial;

        for (size_t idx = 0; idx < axes.size(); idx++) {
            if (axes[idx] < static_cast<int64_t>(num_others)) {
                in_dims[axes[idx]] = 1;
            } else {
                in_dims[(num_dims - axes[idx] - 1 + num_others)] = 1;
            }
        }

        auto output_tensor = output_layout.get_tensor();
        for (size_t idx = 0; idx < output_layout.get_rank(); idx++) {
            output_tensor.raw[idx] = in_dims[idx];
        }

        output_layout.set_tensor(output_tensor);
    }
}

// Builds the oneDNN src/dst memory descriptors of a reduce node. Used both when the primitive is created and when it
// is loaded from a cached blob, so that the imported primitive descriptor matches the one that was serialized.
static std::pair<dnnl::memory::desc, dnnl::memory::desc> get_reduction_memory_descs(const kernel_impl_params& impl_params) {
    auto prim = impl_params.typed_desc<reduce>();
    auto input_layout = impl_params.get_input_layout(0);
    auto output_layout = impl_params.get_output_layout();

    // A clDNN Reduce reorders un-reduced axes of its output tensor to b-f and spatial order when keep_dims is false.
    // oneDNN reduction does not allow this. So this function reverts it.
    reorder_unreduced_axis_no_fusion(impl_params, input_layout, output_layout, prim->axes);

    return {onednn::layout_to_memory_desc_blocked(input_layout, dnnl::memory::format_tag::undef),
            onednn::layout_to_memory_desc_blocked(output_layout, dnnl::memory::format_tag::undef)};
}

struct reduction_onednn : typed_primitive_onednn_impl<reduce> {
    using parent = typed_primitive_onednn_impl<reduce>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::reduction_onednn)

protected:
    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<reduction_onednn>(*this);
    }

    static std::shared_ptr<dnnl::reduction::primitive_desc> get_reduction_primitive_descriptor(const kernel_impl_params& impl_params,
                                                                                               const dnnl::primitive_attr& attr = dnnl::primitive_attr()) {
        auto& engine = impl_params.prog->get_engine();
        auto prim = impl_params.typed_desc<reduce>();
        auto [input_md, output_md] = get_reduction_memory_descs(impl_params);

        float p = 0.F;
        float eps = 0.F;
        dnnl::algorithm alg;
        switch (prim->mode) {
            case reduce_mode::mean: alg = dnnl::algorithm::reduction_mean; break;
            case reduce_mode::max: alg = dnnl::algorithm::reduction_max; break;
            case reduce_mode::min: alg = dnnl::algorithm::reduction_min; break;
            case reduce_mode::sum: alg = dnnl::algorithm::reduction_sum; break;
            case reduce_mode::prod: alg = dnnl::algorithm::reduction_mul; break;
            case reduce_mode::sum_square:
                alg = dnnl::algorithm::reduction_norm_lp_power_p_sum;
                p = 2.0F;
                break;
            case reduce_mode::l1:
                alg = dnnl::algorithm::reduction_norm_lp_sum;
                p = 1.0F;
                break;
            case reduce_mode::l2:
                alg = dnnl::algorithm::reduction_norm_lp_sum;
                p = 2.0F;
                break;
            default: throw std::runtime_error("unsupported reduce mode");
        }

        return std::make_shared<dnnl::reduction::primitive_desc>(
            engine.get_onednn_engine(),
            alg,
            input_md,
            output_md,
            p,
            eps,
            attr);
    }

public:
    void save(BinaryOutputBuffer& ob) const override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::save(ob);

        const dnnl::reduction::primitive_desc *typed_pd
            = reinterpret_cast<const dnnl::reduction::primitive_desc *>(&_pd);

        dnnl::algorithm alg = typed_pd->get_algorithm();
        ob << make_data(&alg, sizeof(dnnl::algorithm));
        ob << typed_pd->get_p();
        ob << typed_pd->get_epsilon();

        ob << get_cache_blob();
#endif
    }

    void load(BinaryInputBuffer& ib) override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::load(ib);

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());

        dnnl::algorithm alg;
        ib >> make_data(&alg, sizeof(dnnl::algorithm));

        // The descriptors must be built exactly as in get_reduction_primitive_descriptor(): the raw output layout of a
        // keep_dims=false reduce (lower rank with the new shape inference, moved axes with the legacy one) does not
        // describe the same reduction to oneDNN.
        auto [input_md, output_md] = get_reduction_memory_descs(*impl_params);

        float p, eps;
        ib >> p >> eps;

        auto prim_desc = std::make_shared<dnnl::reduction::primitive_desc>(ib.get_engine().get_onednn_engine(), alg, input_md, output_md, p, eps, *_attrs);
        _pd = *prim_desc;

        std::vector<uint8_t> prim_cache;
        ib >> prim_cache;

        _scratchpad_md = _pd.scratchpad_desc();

        _prim = make_primitive_from_blob(prim_cache);
#endif
    }

    static std::unique_ptr<primitive_impl> create(const reduce_node& arg, const kernel_impl_params& impl_params) {
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        auto attr = impl_params.attrs_onednn;
        auto prim_desc = get_reduction_primitive_descriptor(impl_params, *attr);

        return std::make_unique<reduction_onednn>(engine, config, attr, *prim_desc);
    }
};

std::unique_ptr<primitive_impl> ReduceImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<reduce>());
    return onednn::reduction_onednn::create(static_cast<const reduce_node&>(node), params);
}

}  // namespace onednn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::reduction_onednn)
