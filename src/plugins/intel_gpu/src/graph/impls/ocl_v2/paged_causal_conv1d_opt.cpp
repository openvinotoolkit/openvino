// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "paged_causal_conv1d_opt.hpp"

#include <algorithm>
#include <limits>

#include "activation_inst.h"
#include "intel_gpu/primitives/paged_causal_conv1d.hpp"
#include "ocl_v2/utils/fused_ops_jitter.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

enum class ScalarArg : size_t {
    sequence_count,
    hidden_size,
    input_token_stride,
    input_hidden_stride,
    state_block_stride,
    state_hidden_stride,
    state_kernel_stride,
    weight_hidden_stride,
    weight_kernel_stride,
    bias_hidden_stride,
    output_token_stride,
    output_hidden_stride,
    state_block_count,
    token_count,
    tokens_per_item,
    input_offset,
    state_offset,
    weight_offset,
    bias_offset,
    subsequence_offset,
    block_indices_offset,
    block_begins_offset,
    past_lens_offset,
    cache_interval_offset,
    output_offset,
    scalar_meta_mask,
    seq0_token_begin,
    seq0_token_end,
    seq0_blk_begin,
    seq0_blk_span,
    seq0_past_len,
    seq0_interval,
    seq0_read_blk,
    seq0_write_blk,
    vec_channels,
    count,
};

constexpr size_t scalar_arg_count = static_cast<size_t>(ScalarArg::count);

struct Conv1DSeq0ScalarMeta {
    // Per-buffer usm_host scalar bypass bitmask (active only when sequences == 1):
    //   bit 0 (1):  subsequence_begins   -> seq0_token_begin, seq0_token_end
    //   bit 1 (2):  block_indices_begins -> seq0_blk_begin, seq0_blk_span
    //   bit 2 (4):  block_indices_begins + block_indices -> seq0_read_blk, seq0_write_blk
    //   bit 3 (8):  past_lens            -> seq0_past_len
    //   bit 4 (16): cache_interval       -> seq0_interval
    int32_t scalar_meta_mask = 0;
    int32_t seq0_token_begin = 0;
    int32_t seq0_token_end = 0;
    int32_t seq0_blk_begin = 0;
    int32_t seq0_blk_span = 0;
    int32_t seq0_past_len = 0;
    int32_t seq0_interval = 0;
    int32_t seq0_read_blk = -1;
    int32_t seq0_write_blk = -1;

    bool operator==(const Conv1DSeq0ScalarMeta& rhs) const {
        return scalar_meta_mask == rhs.scalar_meta_mask && seq0_token_begin == rhs.seq0_token_begin && seq0_token_end == rhs.seq0_token_end &&
               seq0_blk_begin == rhs.seq0_blk_begin && seq0_blk_span == rhs.seq0_blk_span && seq0_past_len == rhs.seq0_past_len &&
               seq0_interval == rhs.seq0_interval && seq0_read_blk == rhs.seq0_read_blk && seq0_write_blk == rhs.seq0_write_blk;
    }

    bool operator!=(const Conv1DSeq0ScalarMeta& rhs) const {
        return !(*this == rhs);
    }
};

struct PagedCausalConv1DRuntimeParams : public ImplRuntimeParams {
    Conv1DSeq0ScalarMeta meta{};
};

Conv1DSeq0ScalarMeta extract_conv1d_seq0_meta(const cldnn::primitive_inst& instance) {
    Conv1DSeq0ScalarMeta out{};
    const auto* params = instance.get_impl_params();
    if (params == nullptr || params->input_layouts.size() <= paged_causal_conv1d::CACHE_INTERVAL) {
        return out;
    }

    const auto& subseq_layout = params->input_layouts[paged_causal_conv1d::SUBSEQUENCE_BEGINS];
    const auto& blk_idx_layout = params->input_layouts[paged_causal_conv1d::BLOCK_INDICES];
    const auto& blk_beg_layout = params->input_layouts[paged_causal_conv1d::BLOCK_INDICES_BEGINS];
    const auto& past_layout = params->input_layouts[paged_causal_conv1d::PAST_LENS];
    const auto& cint_layout = params->input_layouts[paged_causal_conv1d::CACHE_INTERVAL];

    if (subseq_layout.count() != 2 || blk_beg_layout.count() < 2 || past_layout.count() < 1 || cint_layout.count() < 1) {
        return out;
    }

    auto get_usm_host_i32_ptr = [&](size_t idx, const cldnn::layout& layout, size_t min_elems, size_t& phys_elems_after_off) -> const int32_t* {
        if (idx >= instance.inputs_memory_count()) {
            return nullptr;
        }
        const auto mem = instance.input_memory_ptr(idx);
        if (mem == nullptr || mem->get_allocation_type() != cldnn::allocation_type::usm_host || mem->buffer_ptr() == nullptr) {
            return nullptr;
        }
        const auto& pitches = layout.get_pitches();
        if (!pitches.empty() && pitches[0] != 1) {
            return nullptr;
        }
        const size_t offset = layout.get_linear_offset();
        const size_t total_elems = mem->size() / sizeof(int32_t);
        if (offset > total_elems || total_elems - offset < min_elems) {
            return nullptr;
        }
        phys_elems_after_off = total_elems - offset;
        return static_cast<const int32_t*>(mem->buffer_ptr()) + offset;
    };

    size_t dummy_cap = 0;
    size_t blk_idx_cap = 0;
    const auto* subseq_ptr = get_usm_host_i32_ptr(paged_causal_conv1d::SUBSEQUENCE_BEGINS, subseq_layout, 2, dummy_cap);
    const auto* blk_idx_ptr = get_usm_host_i32_ptr(paged_causal_conv1d::BLOCK_INDICES, blk_idx_layout, 0, blk_idx_cap);
    const auto* blk_beg_ptr = get_usm_host_i32_ptr(paged_causal_conv1d::BLOCK_INDICES_BEGINS, blk_beg_layout, 2, dummy_cap);
    const auto* past_ptr = get_usm_host_i32_ptr(paged_causal_conv1d::PAST_LENS, past_layout, 1, dummy_cap);
    const auto* cint_ptr = get_usm_host_i32_ptr(paged_causal_conv1d::CACHE_INTERVAL, cint_layout, 1, dummy_cap);

    if (subseq_ptr != nullptr) {
        out.seq0_token_begin = subseq_ptr[0];
        out.seq0_token_end = subseq_ptr[1];
        out.scalar_meta_mask |= (1 << 0);
    }

    if (blk_beg_ptr != nullptr) {
        const int32_t s_blk_begin = blk_beg_ptr[0];
        const int32_t s_blk_end = blk_beg_ptr[1];
        const int32_t s_blk_span = s_blk_end - s_blk_begin;
        out.seq0_blk_begin = s_blk_begin;
        out.seq0_blk_span = s_blk_span;
        out.scalar_meta_mask |= (1 << 1);

        if (blk_idx_ptr != nullptr) {
            if (s_blk_span <= 1) {
                out.seq0_read_blk = -1;
                out.seq0_write_blk = -1;
                out.scalar_meta_mask |= (1 << 2);
            } else if (s_blk_begin >= 0 && static_cast<size_t>(s_blk_begin + 1) < blk_idx_cap) {
                out.seq0_read_blk = blk_idx_ptr[s_blk_begin];
                out.seq0_write_blk = blk_idx_ptr[s_blk_begin + 1];
                out.scalar_meta_mask |= (1 << 2);
            }
        }
    }

    if (past_ptr != nullptr && past_ptr[0] >= 0) {
        out.seq0_past_len = past_ptr[0];
        out.scalar_meta_mask |= (1 << 3);
    }

    if (cint_ptr != nullptr && cint_ptr[0] >= 0) {
        out.seq0_interval = cint_ptr[0];
        out.scalar_meta_mask |= (1 << 4);
    }

    return out;
}

// Token ranges are sized so that a prompt is split into about this many ranges per channel.
constexpr int32_t target_token_ranges = 128;
constexpr int32_t max_tokens_per_item = 16;

class PagedCausalConv1DOptGenerator : public KernelGenerator {
public:
    PagedCausalConv1DOptGenerator() : KernelGenerator("paged_causal_conv1d_opt") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);

        const auto& input_shape = params.get_input_layout(paged_causal_conv1d::INPUT_EMBEDS).get_partial_shape();
        const auto& state_shape = params.get_input_layout(paged_causal_conv1d::CONV_STATE_TABLE).get_partial_shape();
        const auto& bias_shape = params.get_input_layout(paged_causal_conv1d::CONV_BIAS).get_partial_shape();
        const bool has_bias = bias_shape.rank().is_static() && bias_shape.size() == 1 && bias_shape[0].is_static() && bias_shape[0].get_length() != 0;

        jit.make("HIDDEN_SIZE", static_cast<int>(input_shape[1].get_length()));
        jit.make("KERNEL_SIZE", static_cast<int>(state_shape[2].get_length()));
        jit.make("HAS_BIAS", has_bias ? 1 : 0);

        if (params.has_fused_primitives()) {
            const auto& fd = params.fused_desc[0];
            OPENVINO_ASSERT(fd.is_type<activation>() && !fd.has_outer_dep(), "[GPU] Unsupported fused op for PagedCausalConv1DOpt");
            auto p = fd.get_typed_fuse_params<ActivationFuseParams>();
            const auto act_f = p->_desc->activation_function;
            const auto& act_p = p->_desc->additional_params;
            if (act_f != cldnn::activation_func::none) {
                jit.make("HAS_FUSED_ACTIVATION", 1);
                jit.make("NL_M_POST_OP", act_p.a);
                jit.make("NL_N_POST_OP", act_p.b);
                jit.add(make_activation_jit_constants("_POST_OP", act_f, ov::element::f32, ov::element::f32));
            }
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        for (uint32_t i = 0; i < params.input_layouts.size(); i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        for (size_t i = 0; i < scalar_arg_count; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, static_cast<uint32_t>(i)});
        }

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            const auto& input_shape = params.get_input_layout(paged_causal_conv1d::INPUT_EMBEDS).get_partial_shape();
            const auto& seq_shape = params.get_input_layout(paged_causal_conv1d::SUBSEQUENCE_BEGINS).get_partial_shape();

            const int32_t seq_count = seq_shape[0].get_length() > 0 ? static_cast<int32_t>(seq_shape[0].get_length() - 1) : 0;
            const int32_t token_count = static_cast<int32_t>(input_shape[0].get_length());
            const int32_t hidden_size = static_cast<int32_t>(input_shape[1].get_length());

            auto read_pitch = [](const cldnn::layout& layout, size_t idx) -> int32_t {
                const auto& pitches = layout.get_pitches();
                if (idx < pitches.size()) {
                    return static_cast<int32_t>(pitches[idx]);
                }
                return 1;
            };

            const auto& in_layout = params.input_layouts[paged_causal_conv1d::INPUT_EMBEDS];
            const auto& state_layout = params.input_layouts[paged_causal_conv1d::CONV_STATE_TABLE];
            const auto& weight_layout = params.input_layouts[paged_causal_conv1d::CONV_WEIGHT];
            const auto& bias_layout = params.input_layouts[paged_causal_conv1d::CONV_BIAS];
            const auto& out_layout = params.output_layouts[0];
            const auto& bias_shape = bias_layout.get_partial_shape();
            const bool has_bias = bias_shape.rank().is_static() && bias_shape.size() == 1 && bias_shape[0].is_static() && bias_shape[0].get_length() != 0;

            const int32_t input_token_stride = read_pitch(in_layout, 0);
            const int32_t input_hidden_stride = read_pitch(in_layout, 1);

            const int32_t state_block_stride = read_pitch(state_layout, 0);
            const int32_t state_hidden_stride = read_pitch(state_layout, 1);
            const int32_t state_kernel_stride = read_pitch(state_layout, 2);

            const int32_t weight_hidden_stride = read_pitch(weight_layout, 0);
            const int32_t weight_kernel_stride = read_pitch(weight_layout, 2);

            const int32_t bias_hidden_stride = has_bias ? read_pitch(bias_layout, 0) : 0;

            const int32_t output_token_stride = read_pitch(out_layout, 0);
            const int32_t output_hidden_stride = read_pitch(out_layout, 1);

            const int32_t tokens_per_item = std::clamp<int32_t>((token_count + target_token_ranges - 1) / target_token_ranges, 1, max_tokens_per_item);
            const size_t token_ranges = std::max<size_t>(1, (static_cast<size_t>(token_count) + tokens_per_item - 1) / tokens_per_item);

            const bool can_vec4 = (token_ranges >= 16) && (hidden_size >= 256) && ((hidden_size % 4) == 0) && (input_hidden_stride == 1) &&
                                  (output_hidden_stride == 1) && (!has_bias || bias_hidden_stride == 1);
            const int32_t vec_channels = can_vec4 ? 4 : 1;
            const size_t chan_items = std::max<size_t>(1, static_cast<size_t>(hidden_size / vec_channels));

            const size_t max_lws_y = (token_ranges == 1 && chan_items >= 1024) ? 64 : 256;
            const size_t lws_y = std::min<size_t>(max_lws_y, chan_items);
            const size_t gws_y = ((chan_items + lws_y - 1) / lws_y) * lws_y;
            wgs.global = {token_ranges, gws_y, 1};
            wgs.local = {1, lws_y, 1};

            kd.params.scalars.clear();
            std::vector<int32_t> scalars{
                seq_count,
                hidden_size,
                input_token_stride,
                input_hidden_stride,
                state_block_stride,
                state_hidden_stride,
                state_kernel_stride,
                weight_hidden_stride,
                weight_kernel_stride,
                bias_hidden_stride,
                output_token_stride,
                output_hidden_stride,
                static_cast<int32_t>(params.get_input_layout(paged_causal_conv1d::CONV_STATE_TABLE).get_partial_shape()[0].get_length()),
                token_count,
                tokens_per_item,
            };

            auto append_offset = [&scalars](const cldnn::layout& layout) {
                const auto offset = layout.get_linear_offset();
                OPENVINO_ASSERT(offset <= static_cast<size_t>(std::numeric_limits<int32_t>::max()), "PagedCausalConv1D layout offset exceeds int32 range");
                scalars.push_back(static_cast<int32_t>(offset));
            };
            for (const auto& input_layout : params.input_layouts) {
                append_offset(input_layout);
            }
            append_offset(out_layout);

            const Conv1DSeq0ScalarMeta meta =
                (rt_params != nullptr) ? static_cast<const PagedCausalConv1DRuntimeParams*>(rt_params)->meta : Conv1DSeq0ScalarMeta{};
            scalars.push_back(meta.scalar_meta_mask);
            scalars.push_back(meta.seq0_token_begin);
            scalars.push_back(meta.seq0_token_end);
            scalars.push_back(meta.seq0_blk_begin);
            scalars.push_back(meta.seq0_blk_span);
            scalars.push_back(meta.seq0_past_len);
            scalars.push_back(meta.seq0_interval);
            scalars.push_back(meta.seq0_read_blk);
            scalars.push_back(meta.seq0_write_blk);
            scalars.push_back(vec_channels);

            OPENVINO_ASSERT(scalars.size() == scalar_arg_count, "PagedCausalConv1D scalar arguments do not match the kernel signature");

            for (auto v : scalars) {
                scalar_desc desc;
                desc.t = scalar_desc::Types::INT32;
                desc.v.s32 = v;
                kd.params.scalars.push_back(desc);
            }
        }};
    }
};

class PagedCausalConv1DOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::PagedCausalConv1DOptImpl)

    Stage::Ptr paged_causal_conv1d = make_stage<PagedCausalConv1DOptGenerator>();

    PagedCausalConv1DOptImpl() : PrimitiveImplOCL(PagedCausalConv1DOpt::get_type_info_static()) {}
    PagedCausalConv1DOptImpl(const program_node& node, const RuntimeParams& params) : PagedCausalConv1DOptImpl() {
        add_stage(paged_causal_conv1d, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<PagedCausalConv1DOptImpl>(this);
    }

    void update(cldnn::primitive_inst& inst, const RuntimeParams& /*impl_params*/) override {
        update_rt_params(inst);
    }

    void update_rt_params(const cldnn::primitive_inst& instance) override {
        const bool pending_dispatch = paged_causal_conv1d->kd.need_dispatch_data_update;
        const bool pending_args = paged_causal_conv1d->kd.need_args_update;
        update_stages_flags(instance);
        paged_causal_conv1d->kd.need_dispatch_data_update = paged_causal_conv1d->kd.need_dispatch_data_update || pending_dispatch;
        paged_causal_conv1d->kd.need_args_update = paged_causal_conv1d->kd.need_args_update || pending_args;

        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<PagedCausalConv1DRuntimeParams>();
        }
        auto* rt_params = static_cast<PagedCausalConv1DRuntimeParams*>(m_rt_params.get());

        const auto cur_meta = extract_conv1d_seq0_meta(instance);
        if (cur_meta != rt_params->meta) {
            rt_params->meta = cur_meta;
            paged_causal_conv1d->kd.need_dispatch_data_update = true;
            paged_causal_conv1d->kd.need_args_update = true;
        } else if (paged_causal_conv1d->kd.need_dispatch_data_update) {
            paged_causal_conv1d->kd.need_args_update = true;
        }
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        kernel_dump_info.clear_entries();

        cldnn::stream& stream = instance.get_network().get_stream();
        if (instance.can_be_optimized()) {
            return stream.aggregate_events(events, events.size() > 1, instance.is_output());
        }

        update_rt_params(instance);

        return execute_stage(events, instance, *paged_causal_conv1d);
    }
};

}  // namespace

std::unique_ptr<primitive_impl> PagedCausalConv1DOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<paged_causal_conv1d>());
    return std::make_unique<PagedCausalConv1DOptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::PagedCausalConv1DOptImpl)
