// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "sdpa_ref.hpp"

#include <algorithm>
#include <array>
#include <iterator>

#include "../primitive_ocl_base.hpp"
#include "../utils/jitter.hpp"
#include "../utils/kernel_generator.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "kv_cache_inst.h"
#include "scaled_dot_product_attention_inst.h"
#include "sdpa_base.hpp"

namespace ov::intel_gpu::ocl {
namespace {

ov::element::Type get_accumulator_type(const kernel_impl_params& params) {
    auto input_dt = params.get_input_layout(0).data_type;
    // Use f32 accumulator for bf16 inputs to maintain precision
    if (input_dt == ov::element::bf16) {
        return ov::element::f32;
    }
    return input_dt;
}

class SDPARefGenerator : public SDPABase {
public:
    explicit SDPARefGenerator(bool indirect) : SDPABase("sdpa_ref", "", indirect) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override {
        auto jit = SDPABase::get_jit_constants(params);
        jit.add(make_tensors_jit_constants(params));
        auto desc = params.typed_desc<scaled_dot_product_attention>();

        jit.add(make_type_jit_constants("ACCUMULATOR", get_accumulator_type(params)));

        size_t data_inputs_num = get_data_inputs_num(*desc);
        if (desc->attn_mask_val.has_value()) {
            jit.make("STATIC_SCALAR_ATTN_MASK_VALUE", desc->attn_mask_val.value());
            jit.make("HAS_ATTN_MASK_INPUT", 0);
        } else if (sdpa_has_runtime_attn_mask_input(params)) {
            jit.make("HAS_ATTN_MASK_INPUT", 1);
        }
        size_t scale_idx = ScaledDotProductAttentionInputIdx::SCALE;
        if ((data_inputs_num > scale_idx) && (!desc->scale_val.has_value())) {
            jit.make("HAS_SCALE_INPUT", 1);
        } else if (desc->scale_val.has_value()) {
            jit.make("STATIC_SCALE_VALUE", desc->scale_val.value());
        }
        const auto extended_out_order =
            desc->output_transpose_order.empty() ? std::vector<int64_t>{0, 1, 2, 3} : extend_order_in_num_heads_dim(desc->output_transpose_order);
        if (extended_out_order.size() == 4 && extended_out_order != std::vector<int64_t>{0, 1, 2, 3}) {
            static constexpr std::array<const char*, 4> logical_coords = {"b", "f", "y", "x"};
            OPENVINO_ASSERT(std::all_of(extended_out_order.begin(),
                                        extended_out_order.end(),
                                        [](int64_t d) {
                                            return d >= 0 && d < 4;
                                        }),
                            "SDPA: invalid output_transpose_order");
            jit.make("SDPA_OUTPUT_GET_INDEX(b, f, y, x)",
                     std::string("OUTPUT_GET_INDEX(") + logical_coords[extended_out_order[0]] + ", " + logical_coords[extended_out_order[1]] + ", " +
                         logical_coords[extended_out_order[2]] + ", " + logical_coords[extended_out_order[3]] + ")");
        }
        // One scale (and zp) per head-dim channel instead of per token (the GQA decomposition's quantized cache).
        if (SDPABase::has_per_channel_compressed_kv(params)) {
            jit.make("COMPRESSED_PER_CHANNEL", 1);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        auto desc = params.typed_desc<scaled_dot_product_attention>();

        size_t data_inputs_num = desc->input_size();
        if (desc->indirect_axis != -1) {
            data_inputs_num--;
        }

        auto has_zp_input_buffers = desc->get_compression_zp_inputs_num() > 0;
        if (desc->is_kv_compressed) {
            data_inputs_num -= 2;  // key and value compression scales are handled separately

            if (desc->get_compression_zp_inputs_num() > 0) {
                data_inputs_num -= 2;  // key and value compression zp are handled separately
            }
        }

        for (uint32_t i = 0; i < data_inputs_num; i++) {
            if (i == ScaledDotProductAttentionInputIdx::ATTN_MASK && !sdpa_has_runtime_attn_mask_input(params)) {
                continue;
            }
            if (i == ScaledDotProductAttentionInputIdx::SCALE && desc->scale_val.has_value()) {
                continue;
            }
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        auto beam_table_idx = data_inputs_num;
        if (desc->is_kv_compressed) {
            auto key_cache_compression_scale_idx = static_cast<uint32_t>(data_inputs_num);
            auto value_cache_compression_scale_idx = static_cast<uint32_t>(data_inputs_num + 1);

            args.push_back({ArgumentDescriptor::Types::INPUT, key_cache_compression_scale_idx});
            args.push_back({ArgumentDescriptor::Types::INPUT, value_cache_compression_scale_idx});

            if (has_zp_input_buffers) {
                args.push_back({ArgumentDescriptor::Types::INPUT, key_cache_compression_scale_idx + 2});
                args.push_back({ArgumentDescriptor::Types::INPUT, value_cache_compression_scale_idx + 2});
                beam_table_idx += 2;
            }

            beam_table_idx += 2;
        }

        if (m_indirect) {
            args.push_back({ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(beam_table_idx)});
        }

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& impl_param, KernelData& kd, ImplRuntimeParams* rt_params) {
            auto& wgs = kd.params.workGroups;
            auto params = SDPABase::requires_shape_canonicalization(impl_param) ? SDPABase::static_canonicalize_shapes(impl_param) : impl_param;

            if (!params.is_dynamic()) {
                auto desc = params.typed_desc<scaled_dot_product_attention>();
                auto extend_or_default = [](const std::vector<int64_t>& order) {
                    return order.empty() ? std::vector<int64_t>{0, 1, 2, 3} : extend_order_in_num_heads_dim(order);
                };
                const auto extended_input_q_transpose_order = extend_or_default(desc->input_q_transpose_order);
                const auto extended_input_k_transpose_order = extend_or_default(desc->input_k_transpose_order);
                const auto extended_input_v_transpose_order = extend_or_default(desc->input_v_transpose_order);

                const int64_t q_batch = get_batch_size(params.get_input_layout(0), extended_input_q_transpose_order);
                const int64_t k_batch = get_batch_size(params.get_input_layout(1), extended_input_k_transpose_order);
                const int64_t v_batch = get_batch_size(params.get_input_layout(2), extended_input_v_transpose_order);
                const size_t batch_size =
                    ensure_positive_dim(get_broadcast_batch(q_batch, k_batch, v_batch), "batch_size", "SDPA: invalid non-positive ", " in static dispatch");
                const size_t heads_num = ensure_positive_dim(get_num_heads(params.get_input_layout(0), extended_input_q_transpose_order),
                                                             "heads_num",
                                                             "SDPA: invalid non-positive ",
                                                             " in static dispatch");
                const size_t target_seq_len = ensure_positive_dim(get_seq_length(params.get_input_layout(0), extended_input_q_transpose_order),
                                                                  "target_seq_len",
                                                                  "SDPA: invalid non-positive ",
                                                                  " in static dispatch");
                const size_t head_size_u =
                    ensure_positive_dim(SDPABase::get_effective_v_head_size(params), "head_size", "SDPA: invalid non-positive ", " in static dispatch");

                wgs.global = {batch_size * heads_num, target_seq_len, head_size_u};
                wgs.local = {1, 1, head_size_u};
            }
        }};
    }
};

}  // namespace

class SDPARefImpl : public SDPAImplBase {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::SDPARefImpl)
    Stage::Ptr indirect = make_stage<SDPARefGenerator>(true);
    Stage::Ptr regular = make_stage<SDPARefGenerator>(false);

    SDPARefImpl() : SDPAImplBase(SDPARef::get_type_info_static()) {}
    explicit SDPARefImpl(const RuntimeParams& impl_param) : SDPARefImpl() {
        auto params = SDPABase::requires_shape_canonicalization(impl_param) ? SDPABase::static_canonicalize_shapes(impl_param) : impl_param;
        add_stage(regular, params);
        add_stage(indirect, params);
    }

    [[nodiscard]] event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        update_rt_params(instance);
        kernel_dump_info.clear_entries();

        if (need_indirect_load(static_cast<scaled_dot_product_attention_inst&>(instance))) {
            return execute_stage(events, instance, indirect);
        }
        return execute_stage(events, instance, regular);
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        std::vector<BufferDescriptor> internal_buffers;

        auto desc = params.typed_desc<scaled_dot_product_attention>();
        const auto acc_type = get_accumulator_type(params);
        if (!params.is_dynamic()) {
            const auto& k_l = params.input_layouts[1];
            const auto& out_l = params.output_layouts[0];
            auto out_shape = out_l.get_shape();
            size_t head_size_axis = out_shape.size() - 1;
            if (!desc->output_transpose_order.empty()) {
                const auto& order = desc->output_transpose_order;
                OPENVINO_ASSERT(order.size() <= out_shape.size(), "SDPA: output transpose rank exceeds output rank");
                const auto head_size_pos = std::find(order.begin(), order.end(), order.size() - 1);
                OPENVINO_ASSERT(head_size_pos != order.end(), "SDPA: output transpose order is missing the head size axis");
                head_size_axis = out_shape.size() - order.size() + std::distance(order.begin(), head_size_pos);
            }
            // Scratch is [output batch, heads, query length, key length], independent of the V head size.
            out_shape.erase(out_shape.begin() + head_size_axis);
            const size_t buf_size = ov::shape_size(out_shape) * get_seq_length(k_l, desc->input_k_transpose_order);
            internal_buffers.emplace_back(buf_size, acc_type);
        } else {
            internal_buffers.emplace_back(1, acc_type);
        }

        return internal_buffers;
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<SDPARefImpl>(this);
    }
};

std::unique_ptr<primitive_impl> SDPARef::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<scaled_dot_product_attention>());
    return std::make_unique<SDPARefImpl>(params);
}

}  // namespace ov::intel_gpu::ocl

// BIND_BINARY_BUFFER_WITH_TYPE(cldnn::scaled_dot_product_attention)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::SDPARefImpl)
