// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
// Put this file at first to avoid incorrect header files includes order.
// For example, intel_gpu/runtime/utils.hpp will causes compiling error in hash<dnnl::impl::primitive_hashing::key_t>
#include "sdpa_gen_ocl.hpp"
// clang-format on

#include "vl_sdpa_ocl.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#include "../primitive_ocl_base.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/vl_sdpa.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "primitive_inst.h"
#include "sdpa_base.hpp"
#include "vl_sdpa_inst.h"

using namespace cldnn;

namespace ov::intel_gpu::ocl {

namespace {

constexpr size_t vl_sdpa_cu_seqlens_idx = 3;

// Q/K/V/output [tokens, heads, head_size] as the token matrix [tokens, heads * head_size]. A padding of the head axis
// (an in-place crop of a fused QKV tensor) stays a feature padding: a static one is converted to elements, a dynamic one
// is kept in heads only when the kernel receives shape info, and the kernel scales it (PA_*_PAD_UNIT).
std::optional<layout> to_token_matrix(const layout& l, const ov::PartialShape& head_dims, bool has_shape_info) {
    const auto& ps = l.get_partial_shape();
    if (l.format != format::bfyx || ps.size() != 3 || ps[1] != head_dims[1] || ps[2] != head_dims[2]) {
        return std::nullopt;
    }
    const auto heads = ps[1].get_length();
    const auto head_size = ps[2].get_length();
    const auto& pad = l.data_padding;
    for (size_t i = 0; i < pad._lower_size.size(); i++) {
        if (i != 1 && (pad._lower_size[i] != 0 || pad._upper_size[i] != 0 || pad._dynamic_dims_mask[i])) {
            return std::nullopt;
        }
    }
    padding token_pad;
    if (has_shape_info && pad._dynamic_dims_mask[1]) {
        // block2d_layout_fixup_ok() takes a dynamic token-matrix padding on trust as 16 B aligned heads.
        if ((head_size * static_cast<int64_t>(ov::element::Type(l.data_type).size())) % 16 != 0) {
            return std::nullopt;
        }
        padding::DynamicDimsMask mask;
        mask.set(1);
        token_pad = padding({0, pad._lower_size[1]}, {0, pad._upper_size[1]}, mask);
    } else if (pad._lower_size[1] != 0 || pad._upper_size[1] != 0) {
        token_pad = padding({0, pad._lower_size[1] * head_size}, {0, pad._upper_size[1] * head_size});
    }
    return layout(ov::PartialShape{ps[0], heads * head_size}, l.data_type, format::bfyx, token_pad);
}

}  // namespace

std::optional<kernel_impl_params> make_vl_sdpa_pa_view(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<vl_sdpa>();
    const std::vector<int64_t> fused_order{1, 0, 2};
    if (desc->input_q_transpose_order != fused_order || desc->input_k_transpose_order != fused_order || desc->input_v_transpose_order != fused_order ||
        desc->output_transpose_order != fused_order) {
        return std::nullopt;
    }
    if (params.input_layouts.size() <= vl_sdpa_cu_seqlens_idx || params.output_layouts.empty()) {
        return std::nullopt;
    }
    const auto& head_dims = params.input_layouts[0].get_partial_shape();
    if (head_dims.size() != 3 || head_dims[1].is_dynamic() || head_dims[2].is_dynamic()) {
        return std::nullopt;
    }
    const auto& out = params.output_layouts[0];
    if (out.data_padding || out.data_padding.is_dynamic()) {
        return std::nullopt;
    }

    kernel_impl_params view = params;
    const layout empty_input{ov::PartialShape{0}, ov::element::f16, format::bfyx};
    const bool has_shape_info = params.is_dynamic();
    view.input_layouts.assign(paged_attention::PagedAttentionInputIdx::QQ_BIAS_BEGINS + 1, empty_input);
    for (size_t i = 0; i < 3; i++) {
        const auto matrix = to_token_matrix(params.input_layouts[i], head_dims, has_shape_info);
        if (!matrix) {
            return std::nullopt;
        }
        view.input_layouts[i] = *matrix;
    }
    const auto out_matrix = to_token_matrix(out, head_dims, has_shape_info);
    if (!out_matrix) {
        return std::nullopt;
    }
    view.output_layouts = {*out_matrix};
    view.input_layouts[paged_attention::PagedAttentionInputIdx::SUBSEQUENCE_BEGINS] = params.input_layouts[vl_sdpa_cu_seqlens_idx];

    // The shape info stays the op's own: the token matrices read the slots of Q/K/V, SUBSEQUENCE_BEGINS those of cu_seqlens.
    const auto shape_info_offset = [&](size_t port) {
        const auto it = params.in_port_to_shape_info_offset.find(port);
        return it == params.in_port_to_shape_info_offset.end() ? size_t{0} : it->second;
    };
    view.in_port_to_shape_info_offset.clear();
    for (size_t i = 0; i < view.input_layouts.size(); i++) {
        view.in_port_to_shape_info_offset[i] = 0;
    }
    for (size_t i = 0; i < 3; i++) {
        view.in_port_to_shape_info_offset[i] = shape_info_offset(i);
    }
    view.in_port_to_shape_info_offset[paged_attention::PagedAttentionInputIdx::SUBSEQUENCE_BEGINS] = shape_info_offset(vl_sdpa_cu_seqlens_idx);

    view.memory_deps.clear();
    if (const auto it = params.memory_deps.find(vl_sdpa_cu_seqlens_idx); it != params.memory_deps.end()) {
        view.memory_deps[paged_attention::PagedAttentionInputIdx::SUBSEQUENCE_BEGINS] = it->second;
    }

    const auto heads = static_cast<size_t>(head_dims[1].get_length());
    const auto head_size = static_cast<size_t>(head_dims[2].get_length());
    auto pa = std::make_shared<vl_sdpa_pa_view_desc>();
    pa->id = desc->id;
    pa->heads_num = heads;
    pa->kv_heads_num = heads;
    pa->k_head_size = head_size;
    pa->v_head_size = head_size;
    pa->scale_val = 1.0F / std::sqrt(static_cast<float>(head_size));
    pa->write_kv_cache = false;
    view.desc = pa;
    return view;
}

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
class VLSDPAOclImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::VLSDPAOclImpl)

    static constexpr bool prefill = true;
    Stage::Ptr sdpa_ocl_prefill = make_stage<SDPAOclGenerator>(SDPAOclGenerator::Mode::prefill);
    Stage::Ptr sdpa_ocl_prefill_small = make_stage<SDPAOclGenerator>(SDPAOclGenerator::Mode::prefill_small);

    VLSDPAOclImpl() : PrimitiveImplOCL(VLSDPAOcl::get_type_info_static()) {}
    explicit VLSDPAOclImpl(const RuntimeParams& params) : VLSDPAOclImpl() {
        add_stage(sdpa_ocl_prefill, params);
        if (SDPAOclGenerator::supports_small_window(params)) {
            add_stage(sdpa_ocl_prefill_small, params);
        }
        OPENVINO_ASSERT(!_order.empty(), "[GPU] sdpa_ocl cannot serve vl_sdpa ", params.desc->id);
    }

    // Not checked with the host-side block mapping written in execute().
    bool supports_replay() const override {
        return false;
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<VLSDPAOclImpl>(this);
    }

    // blocked_indexes_start_and_gws_mapping: a (block start, subsequence) pair per query block. A block holds at least 8
    // queries (the smallest query block of the PREFILL kernel), and every subsequence may end in a partial one.
    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        const auto& q_dims = params.input_layouts[0].get_partial_shape();
        const auto& cu_seqlens = params.input_layouts[vl_sdpa_cu_seqlens_idx];
        const int64_t tokens = q_dims[0].is_static() ? q_dims[0].get_length() : 0;
        const int64_t subsequences = cu_seqlens.is_static() ? std::max<int64_t>(static_cast<int64_t>(cu_seqlens.count()) - 1, 0) : 0;
        const auto blocks = static_cast<size_t>(ceil_div(std::max<int64_t>(tokens, 1), 8) + subsequences);
        const bool lockable = true;
        const bool shareable = false;
        return {BufferDescriptor(blocks * 2, ov::element::i32, lockable, shareable)};
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        kernel_dump_info.clear_entries();
        cldnn::stream& stream = instance.get_network().get_stream();
        if (instance.can_be_optimized()) {
            return stream.aggregate_events(events, events.size() > 1, instance.is_output());
        }
        // The dispatch (aligned_seq_length()) and the block mapping walk the subsequences from cu_seqlens.
        const auto& cu_seqlens = instance.get_impl_params()->memory_deps.at(vl_sdpa_cu_seqlens_idx);
        OPENVINO_ASSERT(cu_seqlens->count() >= 2,
                        "[GPU] vl_sdpa ",
                        instance.id(),
                        " expects cu_seqlens to contain at least two elements (start/end), got ",
                        cu_seqlens->count());
        update_rt_params(instance);
        const bool small_window = write_block_mapping(instance);
        auto& stage = small_window ? sdpa_ocl_prefill_small : sdpa_ocl_prefill;
        // cu_seqlens values can change the workgroup count or selected stage without changing any tensor shape.
        stage->kd.need_dispatch_data_update = true;
        stage->kd.need_args_update = true;
        return execute_stage(events, instance, stage);
    }

private:
    // The PA PREFILL kernel finds the first query and the subsequence of its workgroup in this table, one entry per query
    // block (SDPAOclGenerator::get_query_block_size()), in the order of the dispatch.
    bool write_block_mapping(cldnn::primitive_inst& instance) const {
        const auto& params = *instance.get_impl_params();
        const auto view = make_vl_sdpa_pa_view(params);
        OPENVINO_ASSERT(view.has_value(), "[GPU] vl_sdpa ", params.desc->id, " cannot be described as a paged-attention PREFILL");

        cldnn::stream& stream = instance.get_network().get_stream();
        const auto& intermediates = instance.get_intermediates_memories();
        OPENVINO_ASSERT(!intermediates.empty(), "[GPU] vl_sdpa ", params.desc->id, " has no block mapping buffer");
        mem_lock<int32_t, mem_lock_type::write> mapping(intermediates[0], stream);
        mem_lock<int32_t, mem_lock_type::read> cu_seqlens(params.memory_deps.at(vl_sdpa_cu_seqlens_idx), stream);

        int64_t max_subsequence_length = 0;
        for (size_t i = 0; i + 1 < cu_seqlens.size(); i++) {
            const auto length = static_cast<int64_t>(cu_seqlens[i + 1]) - cu_seqlens[i];
            max_subsequence_length = std::max(max_subsequence_length, length);
        }
        const bool small_window = sdpa_ocl_prefill_small->kernel && max_subsequence_length <= 128;
        const auto query_block = static_cast<int32_t>(SDPAOclGenerator::get_query_block_size(*view, prefill, small_window));

        size_t index = 0;
        for (size_t i = 0; i + 1 < cu_seqlens.size(); i++) {
            for (int32_t start = cu_seqlens[i]; start < cu_seqlens[i + 1]; start += query_block) {
                OPENVINO_ASSERT(index + 2 <= mapping.size(), "[GPU] vl_sdpa ", params.desc->id, " block mapping overflow");
                mapping[index++] = start;
                mapping[index++] = static_cast<int32_t>(i);
            }
        }
        return small_window;
    }
};
#endif

bool VLSDPAOcl::supported(const kernel_impl_params& params) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    if (!paged_attention::sdpa_ocl_selected(params.get_device_info()) || !params.get_program().get_config().get_enable_sdpa_micro()) {
        return false;
    }
    if (params.input_layouts.size() <= vl_sdpa_cu_seqlens_idx || params.output_layouts.empty()) {
        return false;
    }
    const auto dt = params.input_layouts[0].data_type;
    if (dt != ov::element::f16 && dt != ov::element::bf16) {
        return false;
    }
    for (size_t i = 1; i < 3; i++) {
        if (params.input_layouts[i].data_type != dt) {
            return false;
        }
    }
    if (params.output_layouts[0].data_type != dt || params.input_layouts[vl_sdpa_cu_seqlens_idx].data_type != ov::element::i32) {
        return false;
    }
    return make_vl_sdpa_pa_view(params).has_value() && SDPAOclGenerator::supported(params);
#else
    (void)params;
    return false;
#endif
}

in_out_fmts_t VLSDPAOcl::query_formats(const program_node& node) const {
    assert(node.is_type<vl_sdpa>());
    std::vector<format::type> in_fmts(node.get_dependencies().size(), format::bfyx);
    std::vector<format::type> out_fmts(node.get_outputs_count(), format::bfyx);
    return {in_fmts, out_fmts};
}

bool VLSDPAOcl::validate_impl(const program_node& node) const {
    assert(node.is_type<vl_sdpa>());
    return supported(*node.get_kernel_impl_params());
}

std::unique_ptr<primitive_impl> VLSDPAOcl::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<vl_sdpa>());
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    try {
        return std::make_unique<VLSDPAOclImpl>(params);
    } catch (const std::exception& e) {
        OPENVINO_THROW("Failed to create VLSDPAOclImpl: ", e.what());
    }
#else
    (void)node;
    (void)params;
    OPENVINO_THROW("[GPU] VLSDPAOcl requires oneDNN microkernel support");
#endif
}

}  // namespace ov::intel_gpu::ocl

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
// The CM backend binds cldnn::vl_sdpa when it is built.
#    ifndef ENABLE_CM_FOR_GPU
BIND_BINARY_BUFFER_WITH_TYPE(cldnn::vl_sdpa)
#    endif
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::VLSDPAOclImpl)
#endif
