// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_inst.h"
#include "gather_matmul_inst.h"
#include "grouped_matmul_inst.h"
#include "moe_3gemm_fused_inst.h"
#include "moe_gemm_inst.h"
#include "impls/ocl_v2/moe/moe_3gemm_base.hpp"
#include "pooling_inst.h"
#include "quantize_inst.h"
#include "reorder_inst.h"
#include "eltwise_inst.h"
#include "data_inst.h"
#include "pass_manager.h"
#include "program_helpers.h"
#include "to_string_utils.h"
#ifdef ENABLE_ONEDNN_FOR_GPU
#    include "graph/impls/onednn/utils.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <memory>
#include <tuple>
#include <vector>

using namespace cldnn;

namespace {

inline float clamp(float val) {
    return std::max(std::numeric_limits<float>::lowest(), std::min(std::numeric_limits<float>::max(), val));
}

}  // namespace


void prepare_quantization::prepare_scale_shift_opt(program &p, quantize_node& quantize_node) {
    const auto& stream = p.get_stream();

    program_node &input_low_node = quantize_node.get_dependency(1);
    program_node &input_high_node = quantize_node.get_dependency(2);
    program_node &output_low_node = quantize_node.get_dependency(3);
    program_node &output_high_node = quantize_node.get_dependency(4);

    if (!input_low_node.is_type<data>() || !input_high_node.is_type<data>() ||
        !output_low_node.is_type<data>() || !output_high_node.is_type<data>()) {
        return;
    }

    auto &input_low = input_low_node.as<data>();
    auto &input_high = input_high_node.as<data>();
    auto &output_low = output_low_node.as<data>();
    auto &output_high = output_high_node.as<data>();

    auto mem_input_low = input_low.get_attached_memory_ptr();
    auto mem_input_high = input_high.get_attached_memory_ptr();
    auto mem_output_low = output_low.get_attached_memory_ptr();
    auto mem_output_high = output_high.get_attached_memory_ptr();

    auto scales_layout = mem_input_low->get_layout();

    auto max_size = tensor(0);
    max_size = tensor::max(max_size, mem_input_high->get_layout().get_tensor());
    max_size = tensor::max(max_size, mem_output_low->get_layout().get_tensor());
    max_size = tensor::max(max_size, mem_output_high->get_layout().get_tensor());

    scales_layout.set_tensor(max_size);

    // cldnn::layout::set_tensor() internally uses cldnn::format::dimension()
    // to determine the tensor rank according to the format set.
    // Because cldnn::format requires at least 4 dimensions, scales_layout is treated as a 4D tensor.
    // If scales_layout was promoted from 3D to 4D due to format constraints, revert it back to its original 3D shape.
    if (p.get_engine().get_device_info().supports_immad) {
        auto input_max_rank = std::max({
            mem_input_low->get_layout().get_partial_shape().rank().get_length(),
            mem_input_high->get_layout().get_partial_shape().rank().get_length(),
            mem_output_low->get_layout().get_partial_shape().rank().get_length(),
            mem_output_high->get_layout().get_partial_shape().rank().get_length()
        });

        if (input_max_rank == 3 && scales_layout.get_partial_shape().rank().get_length() == 4) {
            scales_layout.set_partial_shape({scales_layout.batch(), scales_layout.feature(),
                std::max(scales_layout.spatial(0), scales_layout.spatial(1))});
        }
    }

    auto mem_input_scale  = p.get_engine().allocate_memory(scales_layout, false);
    auto mem_input_shift  = p.get_engine().allocate_memory(scales_layout, false);
    auto mem_output_scale = p.get_engine().allocate_memory(scales_layout, false);
    auto mem_output_shift = p.get_engine().allocate_memory(scales_layout, false);

    // Returns the linear offset of idx in layout l, broadcasting dimensions of size 1.
    auto get_offset_safe = [](const layout& l, const tensor& idx) -> size_t {
        const auto sizes = l.get_tensor();
        tensor safe_idx(0);
        for (size_t i = 0; i < safe_idx.raw.size(); i++) {
            safe_idx.raw[i] = sizes.raw[i] > 0 ? idx.raw[i] % sizes.raw[i] : 0;
        }
        return l.get_linear_offset(safe_idx);
    };

    auto lock_memory = [&stream] (memory::ptr memory, std::function<void(std::size_t, float)>& set_data,
                                  std::function<float(size_t)>& get_data) {
        using float_mem_lock = mem_lock<float, mem_lock_type::write>;
        using float16_mem_lock = mem_lock<ov::float16, mem_lock_type::write>;
        using bfloat16_mem_lock = mem_lock<ov::bfloat16, mem_lock_type::write>;
        using locked_memory = std::tuple<std::shared_ptr<float_mem_lock>,
                                         std::shared_ptr<float16_mem_lock>,
                                         std::shared_ptr<bfloat16_mem_lock>>;
        switch (memory->get_layout().data_type) {
            case data_types::f32: {
                std::shared_ptr<float_mem_lock> data_lock_ptr = std::make_shared<float_mem_lock>(memory, stream);
                float* data = data_lock_ptr->data();
                set_data = [data] (size_t idx, float value) {
                    data[idx] = value;
                };
                get_data = [data] (size_t idx) {
                    return data[idx];
                };
                return locked_memory(data_lock_ptr, nullptr, nullptr);
            }
            case data_types::f16: {
                std::shared_ptr<float16_mem_lock> data_lock_ptr = std::make_shared<float16_mem_lock>(memory, stream);
                ov::float16* data = data_lock_ptr->data();
                set_data = [data] (size_t idx, float value) {
                    data[idx] = ov::float16(value);
                };
                get_data = [data] (size_t idx) {
                    return static_cast<float>(data[idx]);
                };
                return locked_memory(nullptr, data_lock_ptr, nullptr);
            }
            case data_types::bf16: {
                std::shared_ptr<bfloat16_mem_lock> data_lock_ptr = std::make_shared<bfloat16_mem_lock>(memory, stream);
                ov::bfloat16* data = data_lock_ptr->data();
                set_data = [data] (size_t idx, float value) {
                    data[idx] = ov::bfloat16(value);
                };
                get_data = [data] (size_t idx) {
                    return static_cast<float>(data[idx]);
                };
                return locked_memory(nullptr, nullptr, data_lock_ptr);
            }
            default:
                throw std::runtime_error("prepare_quantization: Unsupported precision of quantize output values");
        }
    };

    std::function<void(size_t, float)> set_data_input_low;
    std::function<float(size_t)> get_data_input_low;
    auto input_low_locked_memory = lock_memory(mem_input_low, set_data_input_low, get_data_input_low);

    std::function<void(size_t, float)> set_data_input_high;
    std::function<float(size_t)> get_data_input_high;
    auto input_high_locked_memory = lock_memory(mem_input_high, set_data_input_high, get_data_input_high);

    std::function<void(size_t, float)> set_data_output_low;
    std::function<float(size_t)> get_data_output_low;
    auto output_low_locked_memory = lock_memory(mem_output_low, set_data_output_low, get_data_output_low);

    std::function<void(size_t, float)> set_data_output_high;
    std::function<float(size_t)> get_data_output_high;
    auto output_high_locked_memory = lock_memory(mem_output_high, set_data_output_high, get_data_output_high);

    std::function<void(std::size_t, float)> set_data_input_scale;
    std::function<float(size_t)> get_data_input_scale;
    auto input_scale_locked_memory = lock_memory(mem_input_scale, set_data_input_scale, get_data_input_scale);

    std::function<void(size_t, float)> set_data_input_shift;
    std::function<float(size_t)> get_data_input_shift;
    auto input_shift_locked_memory = lock_memory(mem_input_shift, set_data_input_shift, get_data_input_shift);

    std::function<void(size_t, float)> set_data_output_scale;
    std::function<float(size_t)> get_data_output_scale;
    auto output_scale_locked_memory = lock_memory(mem_output_scale, set_data_output_scale, get_data_output_scale);

    std::function<void(size_t, float)> set_data_output_shift;
    std::function<float(size_t)> get_data_output_shift;
    auto output_shift_locked_memory = lock_memory(mem_output_shift, set_data_output_shift, get_data_output_shift);

    bool has_negative_scales = false;
    bool need_post_scale = false;
    bool need_post_shift = false;
    auto primitive = quantize_node.get_primitive();
    int levels = primitive->levels;

    // Visit every element of the scales tensor regardless of its rank (b, f and all spatial dimensions).
    const auto scales_size = scales_layout.get_tensor();
    const auto in_lo_layout = mem_input_low->get_layout();
    const auto in_hi_layout = mem_input_high->get_layout();
    const auto out_lo_layout = mem_output_low->get_layout();
    const auto out_hi_layout = mem_output_high->get_layout();
    const size_t scales_count = scales_size.count();
    for (size_t i = 0; i < scales_count; i++) {
        tensor idx(0);
        size_t rem = i;
        for (size_t d = idx.raw.size(); d-- > 0;) {
            const auto dim = static_cast<size_t>(std::max<tensor::value_type>(scales_size.raw[d], 1));
            idx.raw[d] = static_cast<tensor::value_type>(rem % dim);
            rem /= dim;
        }

        auto s_offset = scales_layout.get_linear_offset(idx);
        float in_lo = get_data_input_low(get_offset_safe(in_lo_layout, idx));
        float in_hi = get_data_input_high(get_offset_safe(in_hi_layout, idx));

        float out_lo = get_data_output_low(get_offset_safe(out_lo_layout, idx));
        float out_hi = get_data_output_high(get_offset_safe(out_hi_layout, idx));
        float in_shift_basic = (static_cast<float>(levels) - 1.F) / (in_hi - in_lo);
        set_data_input_scale(s_offset, in_shift_basic);
        set_data_input_shift(s_offset, -in_lo * in_shift_basic);
        set_data_output_scale(s_offset, (out_hi - out_lo) / (static_cast<float>(levels) - 1.F));
        set_data_output_shift(s_offset, out_lo);

        if (get_data_output_scale(s_offset) != 1.0F) {
            need_post_scale = true;
        }
        if (get_data_output_shift(s_offset) != 0.0F) {
            need_post_shift = true;
        }
        if (get_data_input_scale(s_offset) < 0.0F) {
            has_negative_scales = true;
        }
    }

    bool need_pre_shift = false;
    bool per_tensor_in_scale = true;
    bool per_tensor_in_shift = true;
    bool per_tensor_in_range = true;
    bool per_tensor_out_scale = true;
    bool per_tensor_out_shift = true;
    bool per_tensor_out_range = true;
    float in_scale_val = get_data_input_scale(0);
    float in_shift_val = get_data_input_shift(0);
    float out_scale_val = get_data_output_scale(0);
    float out_shift_val = get_data_output_shift(0);
    float in_lo_val = get_data_input_low(0);
    float in_hi_val = get_data_input_high(0);
    float out_lo_val = get_data_output_low(0);
    float out_hi_val = get_data_output_high(0);
    for (size_t i = 0; i < scales_layout.count(); i++) {
        if (in_scale_val != get_data_input_scale(i)) {
            per_tensor_in_scale = false;
        }
        if (in_shift_val != get_data_input_shift(i)) {
            per_tensor_in_shift = false;
        }
        if (out_scale_val != get_data_output_scale(i)) {
            per_tensor_out_scale = false;
        }
        if (out_shift_val != get_data_output_shift(i)) {
            per_tensor_out_shift = false;
        }
        if (get_data_input_shift(i) != 0.0F) {
            need_pre_shift = true;
        }

        if (in_lo_val != get_data_input_low(i % mem_input_low->get_layout().count()) ||
            in_hi_val != get_data_input_high(i % mem_input_high->get_layout().count())) {
            per_tensor_in_range = false;
        }
        if (out_lo_val != get_data_output_low(i % mem_output_low->get_layout().count()) ||
            out_hi_val != get_data_output_high(i % mem_output_high->get_layout().count())) {
            per_tensor_out_range = false;
        }
    }

    auto out_is_int8 = quantize_node.get_output_layout().data_type == data_types::i8;
    auto out_is_uint8 = quantize_node.get_output_layout().data_type == data_types::u8;
    auto out_is_fp = !out_is_int8 && !out_is_uint8;
    bool need_clamp = levels != 256 || out_is_fp;
    bool need_min_clamp = need_clamp;
    bool need_max_clamp = need_clamp;

    // Check that we can optimize clamp operation for int8 data using saturation clamp only
    if (per_tensor_out_range && !out_is_fp && levels != 256) {
        if ((out_is_int8 && out_lo_val == -128.F) || (out_is_uint8 && out_lo_val == 0.F)) {
            need_min_clamp = false;
        }
        if ((out_is_int8 && out_hi_val == 127.F) || (out_is_uint8 && out_hi_val == 255.F)) {
            need_max_clamp = false;
        }
    }

    if (has_negative_scales) {
        return;
    }

    auto in_scale_prim = std::make_shared<data>(quantize_node.id() + "_in_scale", mem_input_scale);
    auto in_shift_prim = std::make_shared<data>(quantize_node.id() + "_in_shift", mem_input_shift);
    auto out_scale_prim = std::make_shared<data>(quantize_node.id() + "_output_scale", mem_output_scale);
    auto out_shift_prim = std::make_shared<data>(quantize_node.id() + "_output_shift", mem_output_shift);

    std::vector<input_info> quantize_inputs = quantize_node.get_primitive()->input;
    quantize_inputs.push_back(in_scale_prim->id);
    quantize_inputs.push_back(in_shift_prim->id);
    quantize_inputs.push_back(out_scale_prim->id);
    quantize_inputs.push_back(out_shift_prim->id);

    data_types out_dt = !primitive->output_data_types.empty() ? primitive->output_data_types[0].value_or(data_types::f32) : data_types::f32;
    auto new_quantize_prim = std::make_shared<quantize>(quantize_node.id() + "_opt", quantize_inputs, primitive->levels, out_dt);
    new_quantize_prim->origin_op_name = primitive->origin_op_name;
    new_quantize_prim->origin_op_type_name = primitive->origin_op_type_name;

    new_quantize_prim->scale_shift_opt = true;
    new_quantize_prim->need_post_scale = need_post_scale;
    new_quantize_prim->need_post_shift = need_post_shift;
    new_quantize_prim->need_pre_shift = need_pre_shift;
    new_quantize_prim->per_tensor_input_scale = per_tensor_in_scale;
    new_quantize_prim->per_tensor_input_shift = per_tensor_in_shift && need_pre_shift;
    new_quantize_prim->need_clamp = need_clamp;
    new_quantize_prim->need_min_clamp = need_min_clamp;
    new_quantize_prim->need_max_clamp = need_max_clamp;
    new_quantize_prim->per_tensor_input_range = per_tensor_in_range;
    new_quantize_prim->per_tensor_output_range = per_tensor_out_range;
    new_quantize_prim->per_tensor_output_scale = per_tensor_out_scale;
    new_quantize_prim->per_tensor_output_shift = per_tensor_out_shift;

    // Clamp is needed to avoid inf and -inf which are converted to undefined "inf" constant in opencl
    new_quantize_prim->in_scale  = clamp(in_scale_val);
    new_quantize_prim->in_shift  = clamp(in_shift_val);
    new_quantize_prim->in_lo     = clamp(in_lo_val);
    new_quantize_prim->in_hi     = clamp(in_hi_val);
    new_quantize_prim->out_lo    = clamp(out_lo_val);
    new_quantize_prim->out_hi    = clamp(out_hi_val);
    new_quantize_prim->out_scale = clamp(out_scale_val);
    new_quantize_prim->out_shift = clamp(out_shift_val);

    auto& in_scale_node = p.get_or_create(in_scale_prim);
    auto& in_shift_node = p.get_or_create(in_shift_prim);
    auto& out_scale_node = p.get_or_create(out_scale_prim);
    auto& out_shift_node = p.get_or_create(out_shift_prim);
    auto& new_quantize_node = p.get_or_create(new_quantize_prim);

    auto& inputs = p.get_inputs();

    inputs.push_back(&in_scale_node);
    inputs.push_back(&in_shift_node);
    inputs.push_back(&out_scale_node);
    inputs.push_back(&out_shift_node);

    p.replace(quantize_node, new_quantize_node);

    program::add_connection(in_scale_node, new_quantize_node);
    program::add_connection(in_shift_node, new_quantize_node);
    program::add_connection(out_scale_node, new_quantize_node);
    program::add_connection(out_shift_node, new_quantize_node);
    new_quantize_node.add_memory_dependency(in_scale_node);
    new_quantize_node.add_memory_dependency(in_shift_node);
    new_quantize_node.add_memory_dependency(out_scale_node);
    new_quantize_node.add_memory_dependency(out_shift_node);
    p.get_processing_order().insert(&new_quantize_node, &in_shift_node);
    p.get_processing_order().insert(&new_quantize_node, &in_scale_node);
    p.get_processing_order().insert(&new_quantize_node, &out_shift_node);
    p.get_processing_order().insert(&new_quantize_node, &out_scale_node);
}

void prepare_quantization::handle_quantize_node(program& p, quantize_node& quantize_node) {
    if (optimize_quantize(p, quantize_node)) {
        return;
    }

    auto l = quantize_node.get_primitive()->levels;
    if (l > 2 && l <= 256 && !quantize_node.get_scale_shift_opt()) {
        prepare_scale_shift_opt(p, quantize_node);
    }
}

void prepare_quantization::prepare_dequantize_merge(program& p, eltwise_node& eltwise_node) {
    for (size_t i = 1; i < eltwise_node.get_dependencies().size(); i++) {
        if (!eltwise_node.get_dependency(i).is_type<data>()) {
            return;
        }
    }

    auto get_scale_shift_mem = [](const cldnn::eltwise_node& eltw, size_t dep_id) -> memory::ptr {
        OPENVINO_ASSERT(dep_id < eltw.get_dependencies().size(), "[GPU] ", eltw.id(), "Invalid dependency id in dequantize optimization");

        return eltw.get_dependency(dep_id).as<data>().get_attached_memory_ptr();
    };

    const auto& eltw_mode = eltwise_node.get_primitive()->mode;
    if (eltw_mode != eltwise_mode::sum && eltw_mode != eltwise_mode::prod) {
        return;
    }

    auto& input = eltwise_node.input();
    const auto& stream = p.get_stream();

    for (const auto& user : input.get_users()) {
        if (user == &eltwise_node) {
            continue;
        }

        if (!user->is_type<eltwise>() || user->get_dependencies().size() != eltwise_node.get_dependencies().size()) {
            continue;
        }

        auto& eltwise_dep = user->as<eltwise>();
        if (eltwise_dep.get_primitive()->mode != eltwise_node.get_primitive()->mode) {
            continue;
        }

        bool valid_scale_node = true;
        for (size_t i = 1; i < eltwise_dep.get_dependencies().size(); i++) {
            if (!eltwise_dep.get_dependency(i).is_type<data>()) {
                valid_scale_node = false;
            }
        }

        if (!valid_scale_node) {
            continue;
        }

        bool same_params = true;
        for (size_t i = 1; i < eltwise_node.get_dependencies().size(); i++) {
            auto mem0 = get_scale_shift_mem(eltwise_dep, i);
            auto mem1 = get_scale_shift_mem(eltwise_node, i);
            if (mem0->get_layout().bytes_count() != mem1->get_layout().bytes_count()) {
                same_params = false;
                break;
            }

            mem_lock<uint8_t, mem_lock_type::read> mem0_lock{mem0, stream};
            mem_lock<uint8_t, mem_lock_type::read> mem1_lock{mem1, stream};
            auto* ptr0 = mem0_lock.data();
            auto* ptr1 = mem1_lock.data();

            for (size_t j = 0; j < mem0->get_layout().bytes_count(); j++) {
                if (ptr0[j] != ptr1[j]) {
                    same_params = false;
                    break;
                }
            }
            // Avoid mem0 and mem1's memory are inplace, but they have different layout.
            if (!mem0->get_layout().get_partial_shape().compatible(mem1->get_layout().get_partial_shape())) {
                same_params = false;
                break;
            }
        }

        if (same_params) {
            while (!eltwise_node.get_dependencies().empty()) {
                auto& dep = eltwise_node.get_dependency(0);
                program::remove_connection(dep, eltwise_node);
                p.remove_if_dangling(dep);
            }
            p.add_optimized_primitive_info(eltwise_node.id(), {user->id()});
            program::replace_all_usages(eltwise_node, *user);
        }
    }
}

void prepare_quantization::remove_fake_reorders(program& p, reorder_node& reorder_node) {
    if (!reorder_node.is_in_data_flow() || reorder_node.get_users().size() != 1 || reorder_node.get_dependencies().size() != 1) {
        return;
    }

    const auto& usr = reorder_node.get_users().front();
    auto &dep = reorder_node.get_dependency(0);
    const bool is_reorder_node_non_fp = !one_of(reorder_node.get_output_layout().data_type, {data_types::f32, data_types::f16, data_types::bf16});
    if (!usr->is_type<convolution>() || usr->get_input_layout(1).data_type != data_types::i8 || !dep.is_input() ||
        dep.get_output_layout().data_type != data_types::u8 || is_reorder_node_non_fp ||
        dep.get_output_layout().format != reorder_node.get_output_layout().format ||
        dep.get_output_layout().get_tensor() != reorder_node.get_output_layout().get_tensor()) {
        return;
    }

    program::replace_all_usages(reorder_node, dep);
    p.add_optimized_primitive_info(reorder_node.id());
    program::remove_all_connections(reorder_node);
    p.remove_if_dangling(reorder_node);
}

bool prepare_quantization::optimize_quantize(program &p, quantize_node& quantize_node) {
    const auto& stream = p.get_stream();

    auto& input = quantize_node.get_dependency(0);
    auto parallel_quantizes_num = 0;
    for (const auto& usr : input.get_users()) {
        if (usr->is_type<quantize>()) {
            parallel_quantizes_num++;
        }
    }

    if (parallel_quantizes_num < 2) {
        return false;
    }

    auto quantize_prim_first = quantize_node.get_primitive();

    program_node &input_low_node_first = quantize_node.get_dependency(1);
    program_node &input_high_node_first = quantize_node.get_dependency(2);
    program_node &output_low_node_first = quantize_node.get_dependency(3);
    program_node &output_high_node_first = quantize_node.get_dependency(4);

    if (!input_low_node_first.is_type<data>() || !input_high_node_first.is_type<data>() ||
        !output_low_node_first.is_type<data>() || !output_high_node_first.is_type<data>()) {
        return false;
    }

    auto mem_input_low_first = input_low_node_first.as<data>().get_attached_memory_ptr();
    auto mem_input_high_first = input_high_node_first.as<data>().get_attached_memory_ptr();
    auto mem_output_low_first = output_low_node_first.as<data>().get_attached_memory_ptr();
    auto mem_output_high_first = output_high_node_first.as<data>().get_attached_memory_ptr();

    mem_lock<uint8_t, mem_lock_type::read> mem_input_low_lock_first{mem_input_low_first, stream};
    mem_lock<uint8_t, mem_lock_type::read> mem_input_high_lock_first{mem_input_high_first, stream};
    mem_lock<uint8_t, mem_lock_type::read> mem_output_low_lock_first{mem_output_low_first, stream};
    mem_lock<uint8_t, mem_lock_type::read> mem_output_high_lock_first{mem_output_high_first, stream};

    program_node* same_quantize = nullptr;
    for (const auto& usr : input.get_users()) {
        if (!usr->is_type<quantize>() || usr == &quantize_node) {
            continue;
        }

        auto quantize_prim_second = usr->as<quantize>().get_primitive();

        program_node &input_low_node_second = usr->get_dependency(1);
        program_node &input_high_node_second = usr->get_dependency(2);
        program_node &output_low_node_second = usr->get_dependency(3);
        program_node &output_high_node_second = usr->get_dependency(4);

        if (!input_low_node_second.is_type<data>() || !input_high_node_second.is_type<data>() || !output_low_node_second.is_type<data>() ||
            !output_high_node_second.is_type<data>()) {
            continue;
        }

        auto mem_input_low_second = input_low_node_second.as<data>().get_attached_memory_ptr();
        auto mem_input_high_second = input_high_node_second.as<data>().get_attached_memory_ptr();
        auto mem_output_low_second = output_low_node_second.as<data>().get_attached_memory_ptr();
        auto mem_output_high_second = output_high_node_second.as<data>().get_attached_memory_ptr();

        mem_lock<uint8_t, mem_lock_type::read> mem_input_low_lock_second{mem_input_low_second, stream};
        mem_lock<uint8_t, mem_lock_type::read> mem_input_high_lock_second{mem_input_high_second, stream};
        mem_lock<uint8_t, mem_lock_type::read> mem_output_low_lock_second{mem_output_low_second, stream};
        mem_lock<uint8_t, mem_lock_type::read> mem_output_high_lock_second{mem_output_high_second, stream};

        if (mem_input_low_first->count() != mem_input_low_second->count() || mem_input_high_first->count() != mem_input_high_second->count() ||
            mem_output_low_first->count() != mem_output_low_second->count() || mem_output_high_first->count() != mem_output_high_second->count()) {
            continue;
        }

        if (memcmp(mem_input_low_lock_first.data(), mem_input_low_lock_second.data(), mem_input_low_first->size()) != 0 ||
            memcmp(mem_input_high_lock_first.data(), mem_input_high_lock_second.data(), mem_input_high_first->size()) != 0 ||
            memcmp(mem_output_low_lock_first.data(), mem_output_low_lock_second.data(), mem_output_low_first->size()) != 0 ||
            memcmp(mem_output_high_lock_first.data(), mem_output_high_lock_second.data(), mem_output_high_first->size()) != 0) {
            continue;
        }

        if (quantize_prim_first->output_data_types[0] != quantize_prim_second->output_data_types[0] ||
            quantize_prim_first->levels != quantize_prim_second->levels) {
            continue;
        }

        same_quantize = usr;
        break;
    }

    if (!same_quantize) {
        return false;
    }

    while (!quantize_node.get_dependencies().empty()) {
        auto& dep = quantize_node.get_dependency(0);
        program::remove_connection(dep, quantize_node);
        p.remove_if_dangling(dep);
    }

    p.add_optimized_primitive_info(quantize_node.id(), {same_quantize->id()});
    program::replace_all_usages(quantize_node, *same_quantize);

    return true;
}

#ifdef ENABLE_ONEDNN_FOR_GPU
// static_sbzp is a oneDNN quantization mode: only devices and configurations that run oneDNN can take zp * scale
static bool static_sbzp_available(program& p) {
    const auto& info = p.get_engine().get_device_info();
    return info.supports_immad && info.arch != gpu_arch::unknown && p.get_config().get_use_onednn();
}
#endif  // ENABLE_ONEDNN_FOR_GPU

// Fractional floating-point zero points (e.g. GGUF Q4_K) use oneDNN's static_sbzp: w = scale * q - zp * scale.
// Store zp * scale and flag the FC; the OpenCL kernels don't support it.
static void use_zero_point_after_scale(fully_connected_node& fc_node, program& p) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    auto fc_prim = fc_node.get_primitive();
    // static_sbzp needs f16 / bf16 activations
    if (!fc_prim->compressed_weights || !fc_prim->decompression_scale.is_valid() || !fc_prim->decompression_zero_point.is_valid() ||
        fc_prim->decompression_zero_point_after_scale || fc_prim->dynamic_quantized_activation) {
        return;
    }

    if (!static_sbzp_available(p)) {
        return;
    }

    const size_t scale_idx = fc_node.bias_term() ? 3 : 2;
    const size_t zp_idx = scale_idx + 1;
    auto& scale_node = fc_node.get_dependency(scale_idx);
    auto& zp_node = fc_node.get_dependency(zp_idx);
    if (!scale_node.is_type<data>() || !zp_node.is_type<data>()) {
        return;
    }

    const auto in_dt = fc_node.get_input_layout(0).data_type;
    const auto wei_dt = fc_node.get_input_layout(1).data_type;
    const auto& scale_layout = scale_node.get_output_layout();
    const auto& zp_layout = zp_node.get_output_layout();
    if (!one_of(in_dt, {data_types::f16, data_types::bf16}) || !one_of(wei_dt, {data_types::u4, data_types::i4, data_types::u8}) ||
        zp_layout.data_type != in_dt || scale_layout.data_type != in_dt) {
        return;
    }
    if (scale_layout.is_dynamic() || zp_layout.get_partial_shape() != scale_layout.get_partial_shape() || zp_layout.format != scale_layout.format ||
        scale_layout.data_padding || zp_layout.data_padding) {
        return;
    }

    // 2D weights; [N, groups] or [groups, N] scale and zero point with at least two groups along K
    const auto& weights_shape = fc_node.get_input_layout(1).get_partial_shape();
    auto weights_rank = std::count_if(weights_shape.begin(), weights_shape.end(), [](ov::Dimension d) {
        return d.get_length() > 1;
    });
    if (!fc_prim->weights_transposed || weights_rank > 2 || fc_prim->transpose_b_scale != fc_prim->transpose_b_zp) {
        return;
    }
    const auto& param_shape = scale_layout.get_partial_shape();
    if (param_shape.size() != 2 || !one_of(scale_layout.format, {format::bfyx, format::fbyx})) {
        return;
    }
    const bool n_major = fc_prim->transpose_b_zp;
    const size_t rows = static_cast<size_t>(param_shape[n_major ? 0 : 1].get_length());
    const size_t groups = static_cast<size_t>(param_shape[n_major ? 1 : 0].get_length());
    if (groups < 2 || rows * groups != zp_layout.count()) {
        return;
    }
    // the OpenCL kernels no longer take the FC once it is flagged, so the group size must be one oneDNN accepts
    const auto params = onednn::get_fc_decompression_params(*fc_prim, fc_node.get_input_layout(1), scale_layout,
                                                            fc_prim->transpose_b_scale, p.is_new_shape_infer());
    if (!onednn::is_supported_scale_group(params.group_count, params.group_size)) {
        return;
    }

    auto& stream = p.get_stream();
    auto scale_mem = scale_node.as<data>().get_attached_memory_ptr();
    auto zp_mem = zp_node.as<data>().get_attached_memory_ptr();

    // Some IRs store integer zero points as f16 / bf16. Their current path is already exact, so they keep it and only
    // fractional zero points (e.g. GGUF Q4_K) use static_sbzp.
    auto has_fractional_zp = [&](auto tag) {
        using T = decltype(tag);
        mem_lock<T, mem_lock_type::read> zp_lock{zp_mem, stream};
        for (size_t i = 0; i < zp_layout.count(); i++) {
            const float v = static_cast<float>(zp_lock[i]);
            if (v != std::floor(v)) {
                return true;
            }
        }
        return false;
    };
    if (!(in_dt == data_types::f16 ? has_fractional_zp(ov::float16{}) : has_fractional_zp(ov::bfloat16{}))) {
        return;
    }

    // Write [N, groups] in fbyx, the layout the later reorder would produce, to avoid another copy
    auto out_layout = zp_layout;
    if (n_major) {
        out_layout.format = format::fbyx;
    }

    auto zp_after_scale_mem = p.get_engine().allocate_memory(out_layout, false);
    auto compute = [&](auto tag) {
        using T = decltype(tag);
        mem_lock<T, mem_lock_type::read> scale_lock{scale_mem, stream};
        mem_lock<T, mem_lock_type::read> zp_lock{zp_mem, stream};
        mem_lock<T, mem_lock_type::write> out_lock{zp_after_scale_mem, stream};
        // the inputs are [groups][N] in memory when they are [groups, N], or [N, groups] already in fbyx
        const bool in_groups_major = !n_major || scale_layout.format == format::fbyx;
        for (size_t n = 0; n < rows; n++) {
            for (size_t g = 0; g < groups; g++) {
                const size_t i = in_groups_major ? (g * rows) + n : (n * groups) + g;
                out_lock[(g * rows) + n] = T(static_cast<float>(zp_lock[i]) * static_cast<float>(scale_lock[i]));
            }
        }
    };
    if (in_dt == data_types::f16) {
        compute(ov::float16{});
    } else {
        compute(ov::bfloat16{});
    }

    auto zp_after_scale_prim = std::make_shared<data>(zp_node.id() + "_after_scale_" + fc_node.id(), zp_after_scale_mem);
    auto& zp_after_scale_node = p.get_or_create(zp_after_scale_prim);
    p.get_inputs().push_back(&zp_after_scale_node);
    p.get_processing_order().insert(&fc_node, &zp_after_scale_node);
    fc_node.replace_dependency(zp_idx, zp_after_scale_node);  // removes the old zero point if it has no other user
    std::const_pointer_cast<fully_connected>(fc_prim)->decompression_zero_point_after_scale = true;
#endif  // ENABLE_ONEDNN_FOR_GPU
}

std::vector<program_node*> cldnn::reorder_fc_decompression_params_if_needed(fully_connected_node& fc_node, program& p) {
    auto fc_prim = fc_node.get_primitive();
    std::vector<program_node*> new_reorders;
    // Grouped scale/zp of non-transposed weights [K, N] are [K / G, N], so they already have the [groups, N] physical layout.
    if (!fc_prim->compressed_weights || !fc_prim->weights_transposed) {
        return new_reorders;
    }
    // The reorder below assumes NK / KN weight ranks.
    if (fc_prim->weights_layout == ov::intel_gpu::op::FcWeightsLayout::GNK) {
        return new_reorders;
    }

    auto reorder_bfyx = [&](size_t dep_id, cldnn::format format) {
        auto& dep = fc_node.get_dependency(dep_id);
        auto target_layout = dep.get_output_layout();
        target_layout.format = format;
        auto reorder_prim = std::make_shared<reorder>(dep.id() + "_reorder_" + fc_node.id(), dep.id(), target_layout);
        p.add_intermediate(reorder_prim, fc_node, dep_id, true);
        fc_node.get_dependency(dep_id).recalc_output_layout(false);
        new_reorders.push_back(&fc_node.get_dependency(dep_id));
    };

    auto need_reorder = [&](size_t dep_id, size_t weight_rank, bool transpose_b_param) {
        if (!transpose_b_param) {
            return false;
        }
        auto dep_layout = fc_node.get_input_layout(dep_id);
        auto dep_pshape = dep_layout.get_partial_shape();
        auto dep_rank = dep_pshape.size();
        if (dep_rank == 0) {
            // ConvertU4WeightsZeroPointToScalar pass generates scalar const layer
            return false;
        }

        auto groups_idx = dep_rank == 1 ? 0 : weight_rank - 1;
        auto groups_count = dep_pshape[groups_idx].get_length();
        return groups_count > 1;
    };
    // possible cases
    // legacy [K, N, 1, 1] => crop padded dims
    // new shape [1, K, N] => preserve
    auto weights_shape = fc_node.get_input_layout(1).get_partial_shape();
    auto weight_rank = weights_shape.size();
    if (weight_rank >= 3 && weights_shape[0] != 1) {
        // legacy case
        weight_rank = std::count_if(weights_shape.begin(), weights_shape.end(), [](ov::Dimension d) {
            return d.get_length() > 1;
        });

        weight_rank = std::max(static_cast<size_t>(2), weight_rank);
    }

    cldnn::format format = format::fbyx;
    if (weight_rank == 3) {
        format = format::byfx;
    }

    // Already in the target layout (e.g. reordered earlier): a second reorder would be a no-op.
    auto reorder_needed = [&](size_t dep_id, bool transpose_b_param) {
        return need_reorder(dep_id, weight_rank, transpose_b_param) && fc_node.get_input_layout(dep_id).format != format;
    };

    auto decompression_scale_idx = !fc_node.bias_term() ? 2 : 3;
    // OCL/oneDNN kernel requires decompression scale/zp in layout where scale_ofm dimension is innermost
    if (reorder_needed(decompression_scale_idx, fc_prim->transpose_b_scale)) {
        reorder_bfyx(decompression_scale_idx, format);
    }

    if (fc_prim->decompression_zero_point.is_valid()) {
        auto decompression_zp_idx = decompression_scale_idx + 1;
        if (reorder_needed(decompression_zp_idx, fc_prim->transpose_b_zp)) {
            reorder_bfyx(decompression_zp_idx, format);
        }
    }
    return new_reorders;
}

static void optimize_weights_decompression_parameters(fully_connected_node& fc_node, program& p) {
    // u2: whether scale/zp need a reorder depends on the selected impl (CM takes them as they are); decided in select_preferred_formats.
    if (defer_u2_decompression_reorder(fc_node)) {
        return;
    }

    use_zero_point_after_scale(fc_node, p);
    reorder_fc_decompression_params_if_needed(fc_node, p);
}

// Reorder per-group scales/zp to byfx so physical layout is [E, G, N, 1] (N innermost for SIMD reads).
// Mirrors optimize_weights_decompression_parameters for FullyConnected.
static void reorder_decompression_param_to_byfx(program_node& node, size_t dep_id, program& p) {
    if (dep_id >= node.get_dependencies().size()) {
        return;
    }
    auto& dep = node.get_dependency(dep_id);
    const auto dep_layout = dep.get_output_layout();
    const auto dep_pshape = dep_layout.get_partial_shape();
    if (dep_pshape.rank().is_dynamic()) {
        return;
    }
    const auto rank = dep_pshape.size();
    // Groups at index 2; rank-4 trailing dim must be 1 for the bfyx→byfx swap.
    if (rank != 3 && rank != 4) {
        return;
    }
    if (dep_pshape[2].is_dynamic() || dep_pshape[2].get_length() <= 1) {
        return;
    }
    if (rank == 4 && (dep_pshape[3].is_dynamic() || dep_pshape[3].get_length() != 1)) {
        return;
    }
    if (dep_layout.format == cldnn::format::byfx) {
        return;
    }

    auto target_layout = dep_layout;
    target_layout.format = cldnn::format::byfx;
    auto reorder_prim =
        std::make_shared<reorder>(dep.id() + "_byfx_" + node.id(), dep.id(), target_layout);
    p.add_intermediate(reorder_prim, node, dep_id, true);
    node.get_dependency(dep_id).recalc_output_layout(false);
}

static void optimize_gather_matmul_decompression_parameters(gather_matmul_node& node, program& p) {
    auto prim = node.get_primitive();
    reorder_decompression_param_to_byfx(node, gather_matmul::WEIGHT_SCALE, p);
    if (prim->has_zp) {
        reorder_decompression_param_to_byfx(node, gather_matmul::WEIGHT_ZP, p);
    }
}

// onednn grouped matmul reads group-wise scales/zp as [G, K/gs, N] (N innermost), while the graph provides
// [G, N, K/gs]. The reorder to byfx is constant-folded at compile time.
static void optimize_grouped_matmul_decompression_parameters(grouped_matmul_node& node, program& p) {
    auto prim = node.get_primitive();
    if (!prim->compressed_weights) {
        return;
    }
    size_t idx = grouped_matmul::GroupedMatmulInputIdx::OFFSETS + 1;
    reorder_decompression_param_to_byfx(node, idx++, p);
    if (prim->decompression_zero_point.is_valid()) {
        reorder_decompression_param_to_byfx(node, idx, p);
    }
}

static void optimize_moe_gemm_decompression_parameters(moe_gemm_node& node, program& p) {
    auto prim = node.get_primitive();
    // Production has bias; tests may not.
    const size_t scale_idx = prim->has_bias ? static_cast<size_t>(moe_gemm::WEIGHT_SCALE)
                                            : static_cast<size_t>(moe_gemm::WEIGHT_SCALE) - 1;
    const size_t zp_idx = scale_idx + 1;
    if (scale_idx >= node.get_dependencies().size()) {
        return;
    }
    reorder_decompression_param_to_byfx(node, scale_idx, p);
    if (zp_idx < node.get_dependencies().size()) {
        reorder_decompression_param_to_byfx(node, zp_idx, p);
    }
}

// Floating-point zero points of the routed experts use oneDNN's static_sbzp in the grouped GEMM, as for FC: store
// zp * scale and flag the primitive. Integer zero points are kept; their GEMMs stay in static_sazp.
static void use_zero_point_after_scale(moe_node& node, program& p) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    using ov::intel_gpu::ocl::MOE3GemmInputIndex;
    auto prim = node.get_primitive();
    if (!prim->_config.has_zp || prim->decompression_zero_point_after_scale || !static_sbzp_available(p)) {
        return;
    }
    // static_sbzp needs f16 / bf16 activations; the fused MoE takes f16 only
    if (node.get_input_layout(static_cast<size_t>(MOE3GemmInputIndex::HIDDEN_STATES)).data_type != data_types::f16) {
        return;
    }

    constexpr std::array<std::pair<MOE3GemmInputIndex, MOE3GemmInputIndex>, 3> routed{{
        {MOE3GemmInputIndex::SCALE_0, MOE3GemmInputIndex::ZP_0},
        {MOE3GemmInputIndex::SCALE_1, MOE3GemmInputIndex::ZP_1},
        {MOE3GemmInputIndex::SCALE_2, MOE3GemmInputIndex::ZP_2},
    }};
    // Check all three GEMMs before changing any, so the zero points are either all stored as zp * scale or none is
    std::vector<std::pair<size_t, size_t>> to_scale;
    for (const auto& [scale_i, zp_i] : routed) {
        const auto scale_idx = static_cast<size_t>(scale_i);
        const auto zp_idx = static_cast<size_t>(zp_i);
        auto& scale_node = node.get_dependency(scale_idx);
        auto& zp_node = node.get_dependency(zp_idx);
        if (zp_node.get_output_layout().data_type != data_types::f16) {
            continue;
        }
        if (!zp_node.is_type<data>() || !scale_node.is_type<data>()) {
            return;
        }
        const auto& scale_layout = scale_node.get_output_layout();
        const auto& zp_layout = zp_node.get_output_layout();
        if (scale_layout.data_type != data_types::f16 || scale_layout.is_dynamic() || zp_layout.get_partial_shape() != scale_layout.get_partial_shape() ||
            zp_layout.format != scale_layout.format || scale_layout.data_padding || zp_layout.data_padding) {
            return;
        }
        // [num_experts, N, groups(, 1)]: static_sbzp needs at least two groups along K
        const auto& shape = scale_layout.get_shape();
        if (shape.size() < 3 || shape[2] < 2) {
            return;
        }
        to_scale.emplace_back(scale_idx, zp_idx);
    }
    if (to_scale.empty()) {
        return;
    }

    auto& stream = p.get_stream();
    for (const auto& [scale_idx, zp_idx] : to_scale) {
        auto& zp_node = node.get_dependency(zp_idx);
        auto scale_mem = node.get_dependency(scale_idx).as<data>().get_attached_memory_ptr();
        auto zp_mem = zp_node.as<data>().get_attached_memory_ptr();
        auto zp_after_scale_mem = p.get_engine().allocate_memory(zp_node.get_output_layout(), false);
        {
            // scale and zero point have the same shape and layout, so the product is element-wise
            mem_lock<ov::float16, mem_lock_type::read> scale_lock{scale_mem, stream};
            mem_lock<ov::float16, mem_lock_type::read> zp_lock{zp_mem, stream};
            mem_lock<ov::float16, mem_lock_type::write> out_lock{zp_after_scale_mem, stream};
            for (size_t i = 0; i < out_lock.size(); i++) {
                out_lock[i] = ov::float16(static_cast<float>(zp_lock[i]) * static_cast<float>(scale_lock[i]));
            }
        }
        auto zp_after_scale_prim = std::make_shared<data>(zp_node.id() + "_after_scale_" + node.id(), zp_after_scale_mem);
        auto& zp_after_scale_node = p.get_or_create(zp_after_scale_prim);
        p.get_inputs().push_back(&zp_after_scale_node);
        p.get_processing_order().insert(&node, &zp_after_scale_node);
        node.replace_dependency(zp_idx, zp_after_scale_node);  // removes the old zero point if it has no other user
    }
    std::const_pointer_cast<moe_3gemm_fused_compressed>(prim)->decompression_zero_point_after_scale = true;
#endif  // ENABLE_ONEDNN_FOR_GPU
}

static void optimize_moe_3gemm_fused_decompression_parameters(moe_node& node, program& p) {
    using ov::intel_gpu::ocl::MOE3GemmInputIndex;
    auto prim = node.get_primitive();
    use_zero_point_after_scale(node, p);
    const auto& cfg = prim->_config;
    // Routed-expert scales (gate/up/down); zp at +1 when has_zp.
    constexpr std::array<size_t, 3> routed_scale_indices{
        static_cast<size_t>(MOE3GemmInputIndex::SCALE_0),
        static_cast<size_t>(MOE3GemmInputIndex::SCALE_1),
        static_cast<size_t>(MOE3GemmInputIndex::SCALE_2),
    };
    for (size_t idx : routed_scale_indices) {
        reorder_decompression_param_to_byfx(node, idx, p);
        if (cfg.has_zp) {
            reorder_decompression_param_to_byfx(node, idx + 1, p);
        }
    }
    if (cfg.num_shared_expert > 0) {
        constexpr std::array<size_t, 3> shared_scale_indices{
            static_cast<size_t>(MOE3GemmInputIndex::SHARED_GATE_SCALE),
            static_cast<size_t>(MOE3GemmInputIndex::SHARED_UP_SCALE),
            static_cast<size_t>(MOE3GemmInputIndex::SHARED_DOWN_SCALE),
        };
        for (size_t idx : shared_scale_indices) {
            reorder_decompression_param_to_byfx(node, idx, p);
            if (cfg.has_zp) {
                reorder_decompression_param_to_byfx(node, idx + 1, p);
            }
        }
    }
}

void prepare_quantization::run(program& p) {
    auto itr = p.get_processing_order().begin();
    while (itr != p.get_processing_order().end()) {
        const auto& node = (*itr++);
        if (node->is_type<quantize>()) {
            handle_quantize_node(p, node->as<quantize>());
        } else if (node->is_type<eltwise>()) {
            prepare_dequantize_merge(p, node->as<eltwise>());
        } else if (node->is_type<reorder>()) {
            remove_fake_reorders(p, node->as<reorder>());
        } else if (node->is_type<fully_connected>()) {
            optimize_weights_decompression_parameters(node->as<fully_connected>(), p);
        } else if (node->is_type<gather_matmul>()) {
            optimize_gather_matmul_decompression_parameters(node->as<gather_matmul>(), p);
        } else if (node->is_type<grouped_matmul>()) {
            optimize_grouped_matmul_decompression_parameters(node->as<grouped_matmul>(), p);
        } else if (node->is_type<moe_gemm>()) {
            optimize_moe_gemm_decompression_parameters(node->as<moe_gemm>(), p);
        } else if (node->is_type<moe_3gemm_fused_compressed>()) {
            optimize_moe_3gemm_fused_decompression_parameters(node->as<moe_3gemm_fused_compressed>(), p);
        }
    }
}
