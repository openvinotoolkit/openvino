// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "reorder_onednn.hpp"
#include "reorder_inst.h"
#include "impls/onednn/utils.hpp"
#include "primitive_onednn_base.h"
#include "registry/implementation_manager.hpp"

#include <oneapi/dnnl/dnnl.hpp>

#include <memory>
#include <utility>

namespace cldnn {
namespace onednn {

struct reorder_onednn : typed_primitive_onednn_impl<reorder, dnnl::reorder::primitive_desc, dnnl::reorder> {
    using parent = typed_primitive_onednn_impl<reorder, dnnl::reorder::primitive_desc, dnnl::reorder>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::reorder_onednn)

protected:
    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<reorder_onednn>(*this);
    }

    std::unordered_map<int, dnnl::memory> get_arguments(reorder_inst& instance) const override {
        std::unordered_map<int, dnnl::memory> args;

        int input_idx = DNNL_ARG_FROM;
        for (size_t i = 0; i < instance.inputs_memory_count(); i++) {
            auto& input = instance.input_memory(i);
            auto offset = onednn::get_offset(instance.get_input_layout(i),
                                             _pd.dnnl::primitive_desc_base::src_desc(static_cast<int>(i)));
            args.insert({input_idx++, input.get_onednn_memory(_pd.dnnl::primitive_desc_base::src_desc(static_cast<int>(i)), offset)});
        }

        {
            auto& output = instance.output_memory();
            auto offset = onednn::get_offset(instance.get_output_layout(), _pd.dnnl::primitive_desc_base::dst_desc(0));
            args.insert({DNNL_ARG_DST, output.get_onednn_memory(_pd.dnnl::primitive_desc_base::dst_desc(0), offset)});
        }

        return args;
    }

    static std::shared_ptr<dnnl::reorder::primitive_desc> get_reorder_primitive_descriptor(const kernel_impl_params& impl_params,
                                                                                           const dnnl::primitive_attr& attr) {
        auto& engine = impl_params.prog->get_engine();
        auto prim = impl_params.typed_desc<reorder>();

        auto input_layout = impl_params.get_input_layout(0);
        auto output_layout = impl_params.get_output_layout();

        auto input_md = onednn::layout_to_memory_desc_blocked(input_layout, dnnl::memory::format_tag::undef);
        auto output_md = onednn::layout_to_memory_desc_blocked(output_layout, dnnl::memory::format_tag::undef);

        OPENVINO_ASSERT(input_md.get_format_kind() != dnnl::memory::format_kind::any,
                        "[GPU] The format kind of the input memory descriptor of onednn reorder cannot be 'any'.");
        OPENVINO_ASSERT(output_md.get_format_kind() != dnnl::memory::format_kind::any,
                        "[GPU] The format kind of the output memory descriptor of onednn reorder cannot be 'any'.");

        return std::make_shared<dnnl::reorder::primitive_desc>(
            engine.get_onednn_engine(),
            input_md,
            engine.get_onednn_engine(),
            output_md,
            attr);
    }

public:
    void save(BinaryOutputBuffer& ob) const override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::save(ob);

        ob << get_cache_blob();
#endif
    }

    void load(BinaryInputBuffer& ib) override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        parent::load(ib);

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());

        // Match create_reorder_weights: custom blocked weights may need the exact
        // descriptors retained by WeightsReorderParamsOneDNN, even for the same logical shape.
        const auto& input_layout = impl_params->get_input_layout(0);
        const auto& output_layout = impl_params->get_output_layout();
        const auto [input_md, output_md] = [&]() -> std::pair<dnnl::memory::desc, dnnl::memory::desc> {
            if (format::is_weights_format(input_layout.format) || format::is_weights_format(output_layout.format)) {
                const auto prim = impl_params->typed_desc<reorder>();
                const auto weights = std::dynamic_pointer_cast<WeightsReorderParamsOneDNN>(prim->weights_reorder_params);
                if (weights) {
                    const auto expected_bytes = weights->get_input_layout().bytes_count();
                    OPENVINO_ASSERT(input_layout.bytes_count() == expected_bytes,
                                    "[GPU] Cached weights reorder expected ",
                                    expected_bytes,
                                    " input bytes, got ",
                                    input_layout.bytes_count());
                    const auto src_rank = weights->_in_desc ? weights->_in_desc->get_ndims() : 0;
                    const auto dst_rank = weights->_out_desc ? weights->_out_desc->get_ndims() : 0;
                    OPENVINO_ASSERT(src_rank > 0 && dst_rank > 0,
                                    "[GPU] Invalid cached oneDNN weights descriptor ranks: source ",
                                    src_rank,
                                    ", destination ",
                                    dst_rank);
                    return {*weights->_in_desc, *weights->_out_desc};
                }
            }
            return {onednn::layout_to_memory_desc_blocked(input_layout, dnnl::memory::format_tag::undef),
                    onednn::layout_to_memory_desc_blocked(output_layout, dnnl::memory::format_tag::undef)};
        }();

        auto prim_desc = std::make_shared<dnnl::reorder::primitive_desc>(ib.get_engine().get_onednn_engine(),
                                                                         input_md,
                                                                         ib.get_engine().get_onednn_engine(),
                                                                         output_md,
                                                                         *_attrs);
        _pd = *prim_desc;

        std::vector<uint8_t> prim_cache;
        ib >> prim_cache;

        _scratchpad_md = _pd.scratchpad_desc();
        _prim = make_primitive_from_blob(prim_cache);
#endif
    }

    static std::unique_ptr<primitive_impl> create(const reorder_node& arg, const kernel_impl_params& impl_params) {
        bool is_reorder_weights = format::is_weights_format(impl_params.get_input_layout().format) ||
                                  format::is_weights_format(impl_params.get_output_layout().format);
        if (is_reorder_weights) {
            return create_reorder_weights(impl_params);
        }
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        auto attr = impl_params.attrs_onednn;
        auto prim_desc = get_reorder_primitive_descriptor(impl_params, *attr);
        return std::make_unique<reorder_onednn>(engine, config, attr, *prim_desc);
    }

    static std::unique_ptr<primitive_impl> create_reorder_weights(const kernel_impl_params& impl_param) {
        auto& engine = impl_param.prog->get_engine();
        const auto& prim = impl_param.typed_desc<reorder>();
        const auto& weights_params = prim->weights_reorder_params;

        auto onednn_weights_params = std::dynamic_pointer_cast<WeightsReorderParamsOneDNN>(weights_params);

        OPENVINO_ASSERT(impl_param.get_input_layout().bytes_count() == weights_params->get_input_layout().bytes_count(),
                        "[GPU] Input layout doesn't match required reorder weights layout");
        auto input_md = onednn_weights_params ? *onednn_weights_params->_in_desc : onednn::layout_to_memory_desc(weights_params->get_input_layout());
        auto output_md = onednn_weights_params ? *onednn_weights_params->_out_desc : onednn::layout_to_memory_desc(weights_params->get_output_layout());

        auto attr = std::make_shared<dnnl::primitive_attr>();
        auto reorder_prim = std::make_shared<dnnl::reorder::primitive_desc>(
            engine.get_onednn_engine(),
            input_md,
            engine.get_onednn_engine(),
            output_md,
            *attr);

        return std::make_unique<reorder_onednn>(engine, impl_param.prog->get_config(), attr, *reorder_prim);
    }
};

std::unique_ptr<primitive_impl> ReorderImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<reorder>());
    return onednn::reorder_onednn::create(static_cast<const reorder_node&>(node), params);
}

std::unique_ptr<primitive_impl> ReorderImplementationManager::create_impl(const kernel_impl_params& params) const {
    bool is_reorder_weights = format::is_weights_format(params.get_input_layout().format) ||
                              format::is_weights_format(params.get_output_layout().format);
    OPENVINO_ASSERT(is_reorder_weights);

    return onednn::reorder_onednn::create_reorder_weights(params);
}

}  // namespace onednn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::reorder_onednn)
