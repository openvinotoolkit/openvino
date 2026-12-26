// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "strided_slice_inst.h"
#include "primitive_type_base.h"
#include "json_object.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "strided_slice_shape_inference.hpp"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(strided_slice)

layout strided_slice_inst::calc_output_layout(strided_slice_node const& node, kernel_impl_params const& impl_param) {
    auto desc = impl_param.typed_desc<strided_slice>();
    auto input_layout = impl_param.get_input_layout();
    auto output_format = format::get_default_format(desc->out_size.size());
    auto out_shape = desc->out_size;
    std::vector<tensor::value_type> dims_converted;
    for (auto dim : out_shape) {
        dims_converted.push_back(static_cast<tensor::value_type>(dim));
    }
    // extend shape to 4d
    for (size_t i = dims_converted.size(); i < 4; i++) {
        dims_converted.push_back(1);
    }
    auto out_size = cldnn::tensor(output_format, dims_converted);
    return layout{input_layout.data_type, output_format, out_size};
}

template<typename ShapeType>
std::vector<layout> strided_slice_inst::calc_output_layouts(strided_slice_node const& /*node*/, const kernel_impl_params& impl_param) {
    auto desc = impl_param.typed_desc<strided_slice>();
    const auto& input0_layout = impl_param.get_input_layout(0);
    auto input0_shape = input0_layout.get<ShapeType>();

    const auto& constant_mem = impl_param.memory_deps;
    const auto& begin_data = desc->begin;
    const auto& end_data = desc->end;
    const auto& strides_data = desc->strides;

    ov::op::v1::StridedSlice op;
    auto get_param_shape = [&](const std::vector<int64_t>& data, size_t dep_idx) -> ShapeType {
        if (!data.empty()) {
            return ShapeType(ov::Shape{data.size()});
        }
        if (impl_param.input_layouts.size() > dep_idx) {
            return impl_param.get_input_layout(dep_idx).get<ShapeType>();
        }
        return ShapeType::dynamic(1);
    };

    auto fallback_layout = [&]() -> std::vector<layout> {
        auto num_of_axis_mask_bit = [](const std::vector<int64_t>& mask) -> size_t {
            size_t count = 0;
            for (size_t i = 0; i < mask.size(); i++) {
                if (mask[i]) {
                    count++;
                }
            }
            return count;
        };
        const auto& input0_pshape = input0_layout.get_partial_shape();
        if (input0_pshape.rank().is_static()) {
            auto output_len = input0_pshape.size();
            const size_t num_of_new_axis_bit = num_of_axis_mask_bit(desc->new_axis_mask);
            size_t num_of_shrink_axis_bit = 0;
            for (size_t i = 0; i < desc->shrink_axis_mask.size(); i++) {
                // new_axis_mask has higher priority than shrink_axis_mask at the same position.
                const bool is_new_axis = i < desc->new_axis_mask.size() && desc->new_axis_mask[i];
                if (desc->shrink_axis_mask[i] && !is_new_axis) {
                    num_of_shrink_axis_bit++;
                }
            }
            output_len += num_of_new_axis_bit;
            if (output_len >= num_of_shrink_axis_bit) {
                output_len -= num_of_shrink_axis_bit;
            }
            return { layout{ov::PartialShape::dynamic(output_len), input0_layout.data_type, format::get_default_format(output_len)} };
        }
        return { layout{ov::PartialShape::dynamic(), input0_layout.data_type, input0_layout.format} };
    };

    ShapeType begin_shape = get_param_shape(begin_data, 1);
    ShapeType end_shape = get_param_shape(end_data, 2);
    ShapeType strides_shape = get_param_shape(strides_data, 3);

    const bool all_const_params = (!begin_data.empty() || constant_mem.count(1) > 0)
        && (!end_data.empty() || constant_mem.count(2) > 0)
        && (!strides_data.empty() || constant_mem.count(3) > 0);
    if (!all_const_params &&
        (!begin_shape.rank().compatible(1) || !end_shape.rank().compatible(1) || !strides_shape.rank().compatible(1))) {
        return fallback_layout();
    }

    std::vector<ShapeType> input_shapes = {
        std::move(input0_shape),
        begin_shape,
        end_shape,
        strides_shape
    };

    op.set_friendly_name(desc->id);
    op.set_begin_mask(desc->begin_mask);
    op.set_end_mask(desc->end_mask);
    op.set_new_axis_mask(desc->new_axis_mask);
    op.set_shrink_axis_mask(desc->shrink_axis_mask);
    op.set_ellipsis_mask_mask(desc->ellipsis_mask);

    std::unordered_map<size_t, ov::Tensor> const_data;
    std::array<std::optional<cldnn::mem_lock<uint8_t, mem_lock_type::read>>, 3> mem_locks;
    auto add_const_param = [&](size_t dep_idx, const std::vector<int64_t>& data, const ShapeType& shape) {
        if (!data.empty()) {
            const_data.emplace(
                dep_idx,
                make_tensor({shape, data_types::i64, format::bfyx},
                            const_cast<void*>(static_cast<const void*>(data.data()))));
        } else if (constant_mem.count(dep_idx) > 0) {
            auto mem = constant_mem.at(dep_idx);
            auto& lock = mem_locks[dep_idx - 1].emplace(mem, impl_param.get_stream());
            const_data.emplace(dep_idx, make_tensor(mem->get_layout(), lock.data()));
        }
    };

    add_const_param(1, begin_data, begin_shape);
    add_const_param(2, end_data, end_shape);
    add_const_param(3, strides_data, strides_shape);

    auto output_shapes = ov::op::v1::shape_infer(&op, input_shapes, ov::make_tensor_accessor(const_data));
    if (output_shapes[0].rank().is_dynamic()) {
        return fallback_layout();
    }

    auto output_format = format::get_default_format(output_shapes[0].size());

    return { layout{output_shapes[0], input0_layout.data_type, output_format} };
}

template std::vector<layout> strided_slice_inst::calc_output_layouts<ov::PartialShape>(strided_slice_node const& node, const kernel_impl_params& impl_param);

std::string strided_slice_inst::to_string(strided_slice_node const& node) {
    auto desc = node.get_primitive();
    auto node_info = node.desc_to_json();
    auto& input = node.input();

    std::stringstream primitive_description;

    json_composite strided_slice_info;
    strided_slice_info.add("input id", input.id());
    std::vector<std::string> dependencies_info = {"begin_param id", "end_param id", "stride_param id"};
    for (size_t i = 1; i < node.get_dependencies().size(); ++i) {
        strided_slice_info.add(dependencies_info[i - 1], node.get_dependency(i).id());
    }
    strided_slice_info.add("begin", node.get_primitive()->begin);
    strided_slice_info.add("end", node.get_primitive()->end);
    strided_slice_info.add("strides", node.get_primitive()->strides);
    strided_slice_info.add("begin mask", node.get_primitive()->begin_mask);
    strided_slice_info.add("end mask", node.get_primitive()->end_mask);
    strided_slice_info.add("new axis mask", node.get_primitive()->new_axis_mask);
    strided_slice_info.add("shrink axis mask", node.get_primitive()->shrink_axis_mask);
    strided_slice_info.add("ellipsis mask", node.get_primitive()->ellipsis_mask);

    node_info->add("strided_slice info", strided_slice_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

void strided_slice_inst::on_execute() {
    update_output_memory();
}

void strided_slice_inst::update_output_memory() {
    OPENVINO_ASSERT(!_outputs.empty(), "outputs is empty.");
    OPENVINO_ASSERT(_node != nullptr, "_node should not be nullptr.");
    if (!can_be_optimized()) {
        return;
    }

    build_deps();

    if (input_memory_ptr() == nullptr) {
        return;
    }

    if (static_cast<bool>(_outputs[0]) && _network.get_engine().is_the_same_buffer(output_memory(), input_memory())) {
        return;
    }

    GPU_DEBUG_TRACE_DETAIL << id() << " : update_output_memory with mem of input " << get_node().get_dependency(0).id()
                           << " : " << input_memory_ptr()->buffer_ptr() << std::endl;
    // Can_be_optimized nodes are allocating from memory_pool too. In this case,
    // we need release the legacy output memory from memory pool explicitly.
    if (static_cast<bool>(_outputs[0]) &&
        get_node().get_program().get_config().get_enable_memory_pool()) {
        get_network().get_memory_pool().release_memory(_outputs[0].get(), get_node().get_unique_id(), get_node().id(), get_network_id());
    }
    _outputs[0] = input_memory_ptr();
    _mem_allocated = false;
}

strided_slice_inst::typed_primitive_inst(network& network, strided_slice_node const& node)
    : parent(network, node) {}

}  // namespace cldnn
