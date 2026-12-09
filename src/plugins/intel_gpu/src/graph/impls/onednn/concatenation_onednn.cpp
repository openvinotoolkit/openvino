// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "concatenation_onednn.hpp"

#include <memory>
#include <oneapi/dnnl/dnnl.hpp>

#include "concatenation_inst.h"
#include "primitive_onednn_base.h"
#include "registry/implementation_manager.hpp"
namespace cldnn {
namespace onednn {

struct concatenation_onednn : typed_primitive_onednn_impl<concatenation, dnnl::concat::primitive_desc, dnnl::concat> {
    using parent = typed_primitive_onednn_impl<concatenation, dnnl::concat::primitive_desc, dnnl::concat>;
    using parent::parent;

    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::onednn::concatenation_onednn)

protected:
    std::unique_ptr<primitive_impl> clone() const override {
        return std::make_unique<concatenation_onednn>(*this);
    }

    std::unordered_map<int, dnnl::memory> get_arguments(concatenation_inst& instance) const override {
        std::unordered_map<int, dnnl::memory> args;
        const uint32_t net_id = instance.get_network().get_id();

        int input_idx = DNNL_ARG_MULTIPLE_SRC;
        for (size_t i = 0; i < instance.inputs_memory_count(); i++) {
            auto& input = instance.input_memory(i);
            const auto src_md = _pd.dnnl::primitive_desc_base::src_desc(static_cast<int>(i));
            auto offset = onednn::get_offset(instance.get_input_layout(i), src_md);
            const int arg_key = input_idx++;
            args.insert({arg_key, get_cached_onednn_memory(net_id, arg_key, input, src_md, offset)});
        }

        {
            auto& output = instance.output_memory();
            const auto dst_md = _pd.dnnl::primitive_desc_base::dst_desc(0);
            auto offset = onednn::get_offset(instance.get_output_layout(), dst_md);
            args.insert({DNNL_ARG_DST, get_cached_onednn_memory(net_id, DNNL_ARG_DST, output, dst_md, offset)});
        }

        // When scratchpad is available, it is used;
        // for example, internal reorder is used.
        if (_scratchpad_md.get_size() != 0) {
            // onednn primitive can have only 1 scratchpad memory.
            auto scratchpad = instance.get_intermediates_memories()[0];
            args.insert({DNNL_ARG_SCRATCHPAD, get_cached_onednn_memory(net_id, DNNL_ARG_SCRATCHPAD, *scratchpad, _scratchpad_md, 0)});
        }

        configure_post_ops_arguments(instance, args);

        return args;
    }

    static std::shared_ptr<dnnl::concat::primitive_desc> get_concatenation_primitive_descriptor(const kernel_impl_params& impl_params,
                                                                                                cldnn::engine& engine,
                                                                                                const dnnl::primitive_attr& attr,
                                                                                                const int64_t axis) {
        std::vector<dnnl::memory::desc> input_mds;
        for (size_t i = 0; i < impl_params.input_layouts.size(); i++) {
            auto input_layout = impl_params.get_input_layout(i);
            input_mds.push_back(onednn::layout_to_memory_desc(input_layout, false, input_layout.format.is_blocked()));
        }

        dnnl::memory::desc output_md;
        auto output_layout = impl_params.get_output_layout();
        output_md = onednn::layout_to_memory_desc(output_layout, false, output_layout.format.is_blocked());

        return std::make_shared<dnnl::concat::primitive_desc>(engine.get_onednn_engine(), output_md, static_cast<int>(axis), input_mds, attr);
    }

public:
    void save(BinaryOutputBuffer& ob) const override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        if (_prim.get(true) == nullptr) {
            ob << false;
            primitive_impl::save(ob);
            return;
        }
        ob << true;

        parent::save(ob);

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ob.getKernelImplParams());
        auto prim = impl_params->typed_desc<concatenation>();
        ob << prim->axis;

        ob << get_cache_blob();
#endif
    }

    void load(BinaryInputBuffer& ib) override {
#ifdef ONEDNN_PRIMITIVE_SERIALIZATION
        bool has_prim;
        ib >> has_prim;

        if (!has_prim) {
            primitive_impl::load(ib);
            return;
        }

        parent::load(ib);

        int64_t prim_axis;
        ib >> prim_axis;

        const kernel_impl_params* impl_params = reinterpret_cast<kernel_impl_params*>(ib.getKernelImplParams());
        auto prim_desc = get_concatenation_primitive_descriptor(*impl_params, ib.get_engine(), *_attrs, prim_axis);
        _pd = *prim_desc;

        std::vector<uint8_t> prim_cache;
        ib >> prim_cache;

        _scratchpad_md = _pd.scratchpad_desc();

        _prim = make_primitive_from_blob(prim_cache);
#endif
    }

    static std::unique_ptr<primitive_impl> create(const concatenation_node& arg, const kernel_impl_params& impl_params) {
        auto& engine = impl_params.prog->get_engine();
        const auto& config = impl_params.prog->get_config();
        if (impl_params.can_be_optimized()) {
            return std::make_unique<concatenation_onednn>(engine, config);
        }
        auto prim = impl_params.typed_desc<concatenation>();
        auto attr = impl_params.attrs_onednn;
        auto prim_desc = get_concatenation_primitive_descriptor(impl_params, impl_params.prog->get_engine(), *attr, prim->axis);

        return std::make_unique<concatenation_onednn>(engine, config, attr, *prim_desc);
    }
};

std::unique_ptr<primitive_impl> ConcatenationImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<concatenation>());
    return onednn::concatenation_onednn::create(static_cast<const concatenation_node&>(node), params);
}

}  // namespace onednn
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::onednn::concatenation_onednn)
