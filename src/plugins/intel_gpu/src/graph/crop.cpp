// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "crop_inst.h"
#include "primitive_type_base.h"
#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/error_handler.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "json_object.h"
#include <string>

#include "variadic_split_shape_inference.hpp"
#include "split_shape_inference.hpp"

namespace cldnn {
GPU_DEFINE_PRIMITIVE_TYPE_ID(crop)

layout crop_inst::calc_output_layout(crop_node const& node, kernel_impl_params const& impl_param) {
    assert(static_cast<bool>(impl_param.desc->output_data_types[0]) == false &&
           "Output data type forcing is not supported for crop_node!");
    auto desc = impl_param.typed_desc<crop>();
    const auto& ref_in_sizes = desc->reference_input;
    const auto in_layout = impl_param.get_input_layout();
    const auto& in_sizes = in_layout.get_tensor();
    const auto& offsets = desc->offsets;

    // Check for borders variant of crop.
    if (ref_in_sizes.batch[0] < 0 || ref_in_sizes.feature[0] < 0 || ref_in_sizes.spatial[0] < 0 ||
        ref_in_sizes.spatial[1] < 0 || ref_in_sizes.spatial[2] < 0) {
        // Ignore not supported dimensions.
        const auto rb_sizes = ref_in_sizes.negate().sub({0, 0, 0, 0, 0});
        const auto lt_sizes = offsets.sub({0, 0, 0, 0, 0});

        const auto out_sizes = in_sizes - (rb_sizes + lt_sizes);

        return layout({in_layout.data_type, in_layout.format, out_sizes});
    }
    return layout({in_layout.data_type, in_layout.format, ref_in_sizes});
}

template<typename ShapeType>
std::vector<layout> crop_inst::calc_output_layouts(const crop_node& node, const kernel_impl_params& impl_param) {
    OPENVINO_ASSERT(static_cast<bool>(impl_param.desc->output_data_types[0]) == false,
           "Output data type forcing is not supported for crop_node!");

    auto desc = impl_param.typed_desc<crop>();
    const auto in_layout = impl_param.get_input_layout(0);
    std::vector<ShapeType> output_shapes = {ShapeType()};
    std::vector<ShapeType> input_shapes = {
        impl_param.input_layouts[0].get<ShapeType>(),
    };
    for (size_t i = 1; i < desc->input.size(); ++i) {
        input_shapes.push_back(impl_param.input_layouts[i].get<ShapeType>());
    }
    int64_t axis = desc->axis;

    // TODO: calling shape_infer for all cropped outpus is redundant... Need to optimize.
    if (desc->op_mode == cldnn::crop_ngraph_op_mode::variadic_split) {
        std::unordered_map<size_t, ov::Tensor> const_data;

        // If axis is negative value, it's not nomralized axis value, so it's non-constant input
        if (axis < 0) {
            OPENVINO_ASSERT(impl_param.memory_deps.count(1) > 0, "[GPU] Can't find Crop(ngraph VariadicSplit op mode) axis values memory dependency");
            auto axis_values_mem = impl_param.memory_deps.at(1);
            cldnn::mem_lock<uint8_t, mem_lock_type::read> axis_values_mem_lock(axis_values_mem, impl_param.get_stream());
            const_data.emplace(1, make_tensor(axis_values_mem->get_layout(), axis_values_mem_lock.data()));
        } else {
            const_data.emplace(1, ov::Tensor(ov::element::i64, ov::Shape{}, static_cast<void*>(&axis)));
        }
        if (impl_param.memory_deps.count(2) > 0) {
            auto split_length_mem = impl_param.memory_deps.at(2);
            cldnn::mem_lock<uint8_t, mem_lock_type::read> split_length_mem_lock(split_length_mem, impl_param.get_stream());
            const_data.emplace(2, make_tensor(split_length_mem->get_layout(), split_length_mem_lock.data()));

            ov::op::v1::VariadicSplit op;
            op.set_friendly_name(desc->id);
            output_shapes = shape_infer(&op, input_shapes, ov::make_tensor_accessor(const_data));
        } else {
            auto input0_layout = impl_param.get_input_layout(0);
            auto out_shape = ov::PartialShape::dynamic(input0_layout.get_partial_shape().size());
            return { layout{out_shape, input0_layout.data_type, input0_layout.format } };
        }
    } else if (desc->op_mode == cldnn::crop_ngraph_op_mode::split) {
        std::unordered_map<size_t, ov::Tensor> const_data;

        // If axis is negative value, it's not nomralized axis value, so it's non-constant input
        if (axis < 0) {
            OPENVINO_ASSERT(impl_param.memory_deps.count(1) > 0, "[GPU] Can't find Crop(ngraph Split op mode) axis values memory dependency");
            auto axis_values_mem = impl_param.memory_deps.at(1);
            cldnn::mem_lock<uint8_t, mem_lock_type::read> axis_values_mem_lock(axis_values_mem, impl_param.get_stream());
            const_data.emplace(1, make_tensor(axis_values_mem->get_layout(), axis_values_mem_lock.data()));
        } else {
            const_data.emplace(1, ov::Tensor(ov::element::i64, ov::Shape{}, static_cast<void*>(&axis)));
        }

        ov::op::v1::Split op;
        op.set_friendly_name(desc->id);
        op.set_num_splits(desc->num_splits);
        output_shapes = shape_infer(&op, input_shapes, ov::make_tensor_accessor(const_data));
    } else if (desc->op_mode == cldnn::crop_ngraph_op_mode::none) {
        // Legacy usage
        if (in_layout.is_dynamic()) {
            auto in_shape = in_layout.get<ShapeType>();
            auto r = (in_shape.rank().is_static())? in_shape.size() : 1;
            return {layout{ShapeType::dynamic(r), in_layout.data_type, format::adjust_to_rank(in_layout.format, r)}};
        }

        const auto& ref_in_sizes = desc->reference_input;
        const auto& in_sizes = in_layout.get_tensor();
        const auto& offsets = desc->offsets;

        // Check for borders variant of crop.
        if (ref_in_sizes.batch[0] < 0 || ref_in_sizes.feature[0] < 0 || ref_in_sizes.spatial[0] < 0 ||
            ref_in_sizes.spatial[1] < 0 || ref_in_sizes.spatial[2] < 0) {
            // Ignore not supported dimensions.
            const auto rb_sizes = ref_in_sizes.negate().sub({0, 0, 0, 0, 0});
            const auto lt_sizes = offsets.sub({0, 0, 0, 0, 0});
            const auto out_sizes = in_sizes - (rb_sizes + lt_sizes);

            return {layout{out_sizes.get_partial_shape(in_layout.get_partial_shape().size(), in_layout.get_rank()), in_layout.data_type, in_layout.format}};
        }
        return {layout{ref_in_sizes.get_partial_shape(in_layout.get_partial_shape().size(), in_layout.get_rank()), in_layout.data_type, in_layout.format}};
    }

    std::vector<layout> output_layouts;
    for (size_t i = 0; i < output_shapes.size(); ++i) {
        output_layouts.push_back(layout({output_shapes[i], in_layout.data_type, in_layout.format}));
    }

    // update split offsets
    const auto& input_shape = impl_param.input_layouts[0].get_partial_shape();
    bool can_update_offsets = input_shape.is_static();
    for (int32_t prev = 0; prev < desc->output_idx && can_update_offsets; ++prev) {
        can_update_offsets = output_layouts[prev].is_static();
    }
    if (can_update_offsets) {
        auto* p_param = const_cast<kernel_impl_params*>(&impl_param);
        ov::Shape startOffset(input_shape.size());
        auto dims = p_param->input_layouts[0].get_partial_shape().size();
        for (int32_t prev = 0; prev < desc->output_idx; prev++) {
            auto prev_crop_shape = output_layouts[prev].get_partial_shape().to_shape();
            for (size_t i = 0; i < dims; ++i) {
                if (prev_crop_shape[i] != input_shape.to_shape()[i]) {
                    startOffset[i] += prev_crop_shape[i];
                }
            }
        }

        if (p_param->input_offsets.empty()) {
            p_param->input_offsets.resize(1);
            p_param->input_offsets[0] = desc->offsets;
        }

        p_param->input_offsets[0] = ov::intel_gpu::tensor_from_dims(startOffset, 0);
    }
    auto output_layout = output_layouts[desc->output_idx];
    if (node.can_runtime_contiguous_subbuffer()) {
        output_layout.data_padding = padding();
    }
    return {output_layout};
}

template std::vector<layout> crop_inst::calc_output_layouts<ov::PartialShape>(crop_node const& node, const kernel_impl_params& impl_param);

std::string crop_inst::to_string(crop_node const& node) {
    const auto& desc = node.get_primitive();
    auto ref_in_sizes = desc->reference_input;
    const auto& offsets = desc->offsets;
    const auto in_layout = node.get_input_layout();
    auto node_info = node.desc_to_json();
    std::stringstream primitive_description;
    json_composite crop_info;

    if (!in_layout.is_dynamic()) {
        const auto& in_sizes = in_layout.get_tensor();

        // Check for borders variant of crop.
        if (ref_in_sizes.batch[0] < 0 || ref_in_sizes.feature[0] < 0 || ref_in_sizes.spatial[0] < 0 ||
            ref_in_sizes.spatial[1] < 0 || ref_in_sizes.spatial[2] < 0) {
            // Ignore not supported dimensions.
            const auto rb_sizes = ref_in_sizes.negate().sub({0, 0, 0, 0, 0});
            const auto lt_sizes = offsets.sub({0, 0, 0, 0, 0});
            ref_in_sizes = in_sizes - (rb_sizes + lt_sizes);
        }
    }
    crop_info.add("reference input size", ref_in_sizes.to_string());
    crop_info.add("offset", offsets.to_string());
    crop_info.add("axis", desc->axis);
    crop_info.add("num_splits", desc->num_splits);
    crop_info.add("output_idx", desc->output_idx);
    crop_info.add("can_runtime_contiguous_subbuffer", node.can_runtime_contiguous_subbuffer());

    node_info->add("crop info", crop_info);
    node_info->dump(primitive_description);

    return primitive_description.str();
}

crop_inst::typed_primitive_inst(network& network, crop_node const& node) : parent(network, node) {
    const auto& ref_in_sizes = argument->reference_input;
    const auto in_layout = node.get_input_layout();
    const auto& offsets = argument->offsets;
    tensor null_tensor {};
    tensor value_tensor { 1, 1, 1, 1, 1 };

    if (in_layout.is_static()) {
        const auto& in_sizes = in_layout.get_tensor();
        // Check for borders variant of crop.
        if (ref_in_sizes.batch[0] < 0 || ref_in_sizes.feature[0] < 0 || ref_in_sizes.spatial[0] < 0 ||
            ref_in_sizes.spatial[1] < 0 || ref_in_sizes.spatial[2] < 0) {
            // Ignore not supported dimensions.
            const auto rb_sizes = ref_in_sizes.negate().sub({0, 0, 0, 0, 0});
            const auto lt_sizes = offsets.sub({0, 0, 0, 0, 0});

            const auto out_sizes = in_sizes - (rb_sizes + lt_sizes);

            CLDNN_ERROR_TENSOR_SIZES_LESS_THAN(node.id(),
                                            "Left/top/lower borders",
                                            lt_sizes,
                                            "0 value",
                                            null_tensor,
                                            "Invalid border size: negative");
            CLDNN_ERROR_TENSOR_SIZES_LESS_THAN(node.id(),
                                            "Right/bottom/upper borders",
                                            rb_sizes,
                                            "0 value",
                                            null_tensor,
                                            "Invalid border size: negative");

            CLDNN_ERROR_TENSOR_SIZES_LESS_THAN(node.id(),
                                            "Input sizes - border sizes",
                                            out_sizes,
                                            "1 value",
                                            value_tensor,
                                            "Invalid border sizes: greater-equal input sizes");
        }

        // check if output sizes matches reference input sizes
        CLDNN_ERROR_TENSOR_SIZES_GREATER_THAN(node.id(),
                                            "Reference input",
                                            ref_in_sizes,
                                            "input sizes",
                                            in_sizes,
                                            "Reference input tensor/ input tensor mismatch");

        // check if offsets do not extend input sizes and if match the output sizes
        CLDNN_ERROR_TENSOR_SIZES_LESS_THAN(node.id(),
                                        "Batch offsets",
                                        offsets,
                                        "0 value",
                                        null_tensor,
                                        "Invalid Batch offset: negative value");
        auto input_size_sub_offsets = in_sizes - offsets;
        CLDNN_ERROR_TENSOR_SIZES_LESS_THAN(node.id(),
                                        "input sizes - offsets",
                                        input_size_sub_offsets,
                                        "reference input sizes",
                                        ref_in_sizes,
                                        "Invalid Batch offset: exceeds data for output!");
    }

    if (!node.is_dynamic() && node.can_be_optimized()) {
        update_output_memory();
    }
}

void crop_inst::on_execute() {
    update_output_memory();
}

void crop_inst::bind_contiguous_subbuffer(const memory::ptr& in_mem,
                                          const layout& out_lay,
                                          size_t byte_offset,
                                          bool prev_execution_skipped) {
    if (_mem_allocated) {
        release_and_clear_output_memory();
    }

    auto& engine = _network.get_engine();
    const auto& cur_tracker = in_mem->get_mem_tracker();
    const void* cur_parent_ptr = in_mem->buffer_ptr();

    memory::ptr sub_mem = nullptr;
    for (size_t s = 0; s < kContiguousSubbufferCacheCapacity; ++s) {
        auto& slot = _contiguous_subbuffer_lru[s];
        if (!slot.valid || slot.sub_mem == nullptr || slot.byte_offset != byte_offset ||
            slot.parent_ptr != cur_parent_ptr || slot.tracker.expired() ||
            slot.tracker.lock() != cur_tracker || slot.out_layout != out_lay) {
            continue;
        }
        slot.lru_tick = ++_contiguous_subbuffer_lru_clock;
        sub_mem = slot.sub_mem;
        break;
    }

    if (!sub_mem) {
        sub_mem = engine.create_subbuffer(*in_mem, out_lay, byte_offset);
        size_t target_slot = 0;
        uint64_t min_tick = UINT64_MAX;
        for (size_t s = 0; s < kContiguousSubbufferCacheCapacity; ++s) {
            if (!_contiguous_subbuffer_lru[s].valid) {
                target_slot = s;
                break;
            }
            if (_contiguous_subbuffer_lru[s].lru_tick < min_tick) {
                min_tick = _contiguous_subbuffer_lru[s].lru_tick;
                target_slot = s;
            }
        }
        auto& dst = _contiguous_subbuffer_lru[target_slot];
        dst.valid = true;
        dst.tracker = cur_tracker;
        dst.parent_ptr = cur_parent_ptr;
        dst.byte_offset = byte_offset;
        dst.out_layout = out_lay;
        dst.sub_mem = sub_mem;
        dst.lru_tick = ++_contiguous_subbuffer_lru_clock;
    }

    if (_outputs[0].get() != sub_mem.get()) {
        auto clear_stale_opt_users = [&](auto& self, primitive_inst* cur_inst) -> void {
            for (auto* user_inst : cur_inst->get_user_insts()) {
                if (!user_inst->can_be_optimized()) {
                    continue;
                }
                if (auto u_mem = user_inst->output_memory_ptr(0)) {
                    if (!engine.is_the_same_buffer(*u_mem, *sub_mem)) {
                        user_inst->clear_output_memory();
                    }
                }
                self(self, user_inst);
            }
        };
        clear_stale_opt_users(clear_stale_opt_users, this);

        _outputs[0] = std::move(sub_mem);
        set_flag(ExecutionFlags::MEMORY_CHANGED);
        if (auto recorder = _network.get_stream().get_recorder()) {
            recorder->stop_recording();
        }
    }

    _max_output_layout_count[0] = out_lay.get_linear_size();
    _mem_allocated = false;
    _is_contiguous_subbuffer_active = true;
    if (!prev_execution_skipped || !can_be_optimized()) {
        set_flag(ExecutionFlags::SHAPE_CHANGED);
    }
    set_can_be_optimized(true);
}

void crop_inst::deactivate_contiguous_subbuffer() {
    if (!_is_contiguous_subbuffer_active) {
        return;
    }

    if (_outputs[0]) {
        auto& engine = _network.get_engine();
        const auto old_tracker = _outputs[0]->get_mem_tracker();
        const auto old_mem = _outputs[0];
        auto clear_aliased_opt_users = [&](auto& self, primitive_inst* cur_inst) -> void {
            for (auto* user_inst : cur_inst->get_user_insts()) {
                if (!user_inst->can_be_optimized()) {
                    continue;
                }
                if (auto u_mem = user_inst->output_memory_ptr(0)) {
                    if ((old_tracker && u_mem->get_mem_tracker() == old_tracker) ||
                        engine.is_the_same_buffer(*u_mem, *old_mem)) {
                        user_inst->clear_output_memory();
                    }
                }
                self(self, user_inst);
            }
        };
        clear_aliased_opt_users(clear_aliased_opt_users, this);
    }

    release_and_clear_output_memory();
    _is_contiguous_subbuffer_active = false;
    set_can_be_optimized(false);
    set_flag(ExecutionFlags::SHAPE_CHANGED);
    set_flag(ExecutionFlags::MEMORY_CHANGED);
    if (auto recorder = _network.get_stream().get_recorder()) {
        recorder->stop_recording();
    }
}

void crop_inst::update_output_memory() {
    if (!can_be_optimized() || _is_contiguous_subbuffer_active) {
        return;
    }

    build_deps();

    if (input_memory_ptr() == nullptr) {
        return;
    }

    if (_outputs[0] && get_network().get_engine().is_the_same_buffer(output_memory(), input_memory())) {
        return;
    }

    // Can_be_optimized nodes are allocating from memory_pool too. In this case,
    // we need release the legacy output memory from memory pool explicitly.
    if (static_cast<bool>(_outputs[0]) &&
        get_node().get_program().get_config().get_enable_memory_pool()) {
        get_network().get_memory_pool().release_memory(_outputs[0].get(), get_node().get_unique_id(), get_node().id(), get_network_id());
    }
    _outputs[0] = _network.get_engine().reinterpret_buffer(input_memory(), _impl_params->get_output_layout());
    _mem_allocated = false;
}

}  // namespace cldnn
