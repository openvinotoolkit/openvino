// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "sdpa_sage.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "../utils/kernels_db.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "sdpa_base.hpp"
#include "sdpa_utils.hpp"

using namespace cldnn;

namespace ov::intel_gpu::ocl {

namespace {

constexpr size_t kSageShapeClasses = 3;

bool is_bhsd_order(const std::vector<int64_t>& order) {
    return order.empty() || order == std::vector<int64_t>{0, 1, 2, 3};
}

bool is_bshd_order(const std::vector<int64_t>& order) {
    return order == std::vector<int64_t>{0, 2, 1, 3};
}

bool is_supported_order(const std::vector<int64_t>& order) {
    return is_bhsd_order(order) || is_bshd_order(order);
}

std::vector<int64_t> effective_order(const std::vector<int64_t>& order) {
    return order.empty() ? std::vector<int64_t>{0, 1, 2, 3} : order;
}

size_t sage_shape_class(int64_t kv_len) {
    if (kv_len < 8192) {
        return 0;
    }
    if (kv_len < 65536) {
        return 1;
    }
    return 2;
}

// Mirrors the hardware bucket rules in sage_attention.cl:
//   2: Xe3 (DEVICE_THREADS_PER_EU >= 10, e.g. Panther Lake)
//   1: Xe2 with >= 32 Xe-cores (Arc Pro B70) or unknown topology
//   0: Xe2 with < 32 Xe-cores (Lunar Lake, B580)
int sage_hw_bucket(const device_info& info) {
    if (info.num_threads_per_eu >= 10) {
        return 2;
    }
    if (info.num_eus_per_sub_slice == 0 || (info.execution_units_count % info.num_eus_per_sub_slice) != 0) {
        return 1;
    }
    const uint32_t xe_cores = info.execution_units_count / info.num_eus_per_sub_slice;
    return xe_cores >= 32 ? 1 : 0;
}

size_t sage_q_subgroups(const device_info& info, int64_t head_dim, size_t shape_cls) {
    if (head_dim != 128) {
        return 8;
    }
    if (sage_hw_bucket(info) == 0) {
        return 16;
    }
    return shape_cls == 0 ? 8 : 16;
}

size_t sage_q_tile(const device_info& info, int64_t head_dim, size_t shape_cls) {
    return 16 * sage_q_subgroups(info, head_dim, shape_cls);
}

struct SageShape {
    int64_t batch;
    int64_t q_len;
    int64_t kv_len;
    int64_t heads_q;
    int64_t heads_kv;
    int64_t head_dim;
};

SageShape get_sage_shape(const RuntimeParams& params) {
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto q_order = effective_order(desc->input_q_transpose_order);
    const auto k_order = effective_order(desc->input_k_transpose_order);
    const auto& q_layout = params.get_input_layout(ScaledDotProductAttentionInputIdx::QUERY);
    const auto& k_layout = params.get_input_layout(ScaledDotProductAttentionInputIdx::KEY);
    return {
        get_batch_size(q_layout, q_order),
        get_seq_length(q_layout, q_order),
        get_seq_length(k_layout, k_order),
        get_num_heads(q_layout, q_order),
        get_num_heads(k_layout, k_order),
        get_head_size(q_layout, q_order),
    };
}

enum class SageStageKind {
    k_centre,
    quantize_q,
    quantize_k,
    attention,
};

class SageStageGenerator : public KernelGenerator {
public:
    SageStageGenerator(SageStageKind kind, size_t shape_cls)
        : KernelGenerator("sage_attention", make_suffix(kind, shape_cls)),
          m_kind(kind),
          m_shape_cls(shape_cls) {}

    [[nodiscard]] KernelData get_kernel_data(const RuntimeParams& params) const override {
        const std::string kname = kernel_name();
        const std::string entry = get_entry_point(params);

        KernelData kd;
        kd.code = std::make_shared<KernelString>();
        kd.code->language = KernelLanguage::OCLC_V2;
        kd.code->entry_point = entry;
        kd.code->options = get_build_options(params);
        kd.code->batch_compilation = false;
        kd.code->has_microkernels = false;
        kd.code->str = "#define SAGE_SELECT_KERNEL\n#define " + kernel_selector_macro() + "\n#define " + kname + " " + entry + "\n" +
                       std::string(SourcesDB::get_kernel_template("sage_attention"));

        kd.params.arguments = get_arguments_desc(params);
        kd.params.layerID = params.desc->id;
        kd.update_dispatch_data_func = get_dispatch_data_func();
        kd.need_args_update = true;
        kd.need_dispatch_data_update = true;
        GPU_DEBUG_TRACE_DETAIL << "[ocl::sdpa::sage] " << params.desc->id << " " << kname << " (cls=" << m_shape_cls << "): " << kd.code->options << "\n";
        return kd;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[kind = m_kind, shape_cls = m_shape_cls](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            const auto desc = params.typed_desc<scaled_dot_product_attention>();
            const auto s = get_sage_shape(params);
            const size_t batch = ensure_positive_dim(s.batch, "batch", "SDPASage: invalid non-positive ");
            const size_t q_len = ensure_positive_dim(s.q_len, "q_len", "SDPASage: invalid non-positive ");
            const size_t kv_len = ensure_positive_dim(s.kv_len, "kv_len", "SDPASage: invalid non-positive ");
            const size_t heads_q = ensure_positive_dim(s.heads_q, "heads_q", "SDPASage: invalid non-positive ");
            const size_t heads_kv = ensure_positive_dim(s.heads_kv, "heads_kv", "SDPASage: invalid non-positive ");

            const size_t q_tile = sage_q_tile(params.get_device_info(), s.head_dim, shape_cls);
            const size_t q_blocks = ceil_div(q_len, q_tile);
            const size_t q_pad = q_blocks * q_tile;
            const size_t kv_pad = ceil_div(kv_len, 64) * 64;

            auto& wgs = kd.params.workGroups;
            std::vector<int32_t> scalars;
            switch (kind) {
            case SageStageKind::k_centre:
                wgs.local = {256, 1, 1};
                wgs.global = {batch * heads_kv * 256, 1, 1};
                scalars = {static_cast<int32_t>(batch), static_cast<int32_t>(kv_len), static_cast<int32_t>(heads_kv)};
                break;
            case SageStageKind::quantize_q:
                wgs.local = {q_tile, 1, 1};
                wgs.global = {batch * heads_q * q_tile, q_blocks, 1};
                scalars = {static_cast<int32_t>(batch), static_cast<int32_t>(q_len), static_cast<int32_t>(heads_q), static_cast<int32_t>(q_pad)};
                break;
            case SageStageKind::quantize_k: {
                const size_t k_blocks = ceil_div(kv_pad / 16, 8);
                wgs.local = {128, 1, 1};
                wgs.global = {batch * heads_kv * k_blocks * 128, 1, 1};
                scalars = {static_cast<int32_t>(batch), static_cast<int32_t>(kv_len), static_cast<int32_t>(heads_kv), static_cast<int32_t>(kv_pad)};
                break;
            }
            case SageStageKind::attention: {
                int32_t causal_mode = 0;
                if (desc->is_causal) {
                    causal_mode = (desc->causal_lower_right || q_len == kv_len) ? 1 : 2;
                }
                wgs.local = {q_tile, 1, 1};
                wgs.global = {q_blocks * q_tile, batch * heads_q, 1};
                scalars = {
                    static_cast<int32_t>(batch),
                    static_cast<int32_t>(q_len),
                    static_cast<int32_t>(kv_len),
                    static_cast<int32_t>(heads_q),
                    static_cast<int32_t>(heads_kv),
                    static_cast<int32_t>(q_pad),
                    static_cast<int32_t>(kv_pad),
                    causal_mode,
                };
                break;
            }
            }

            kd.params.scalars.clear();
            for (const auto v : scalars) {
                ScalarDescriptor d;
                d.t = ScalarDescriptor::Types::INT32;
                d.v.s32 = v;
                kd.params.scalars.push_back(d);
            }
        }};
    }

protected:
    // Internal buffers:
    //   0: k_mean    [B, Hkv, D] f32
    //   1: q8        [B, Hq, q_pad_alloc, D] i8
    //   2: q_scale   [B, Hq, q_pad_alloc] f32
    //   3: q_bound   [B, Hq, q_pad_alloc] f32
    //   4: k8_packed [B, Hkv, kv_pad/16, D/32, 8, 16] u32
    //   5: k_scale   [B, Hkv, kv_pad] f32
    //   6: k_bound   [B, Hkv, kv_pad/16] f32
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        using T = ArgumentDescriptor::Types;
        switch (m_kind) {
        case SageStageKind::k_centre:
            // k, k_mean, batch, kv_len, kv_heads
            return {{T::INPUT, 1}, {T::INTERNAL_BUFFER, 0}, {T::SCALAR, 0}, {T::SCALAR, 1}, {T::SCALAR, 2}};
        case SageStageKind::quantize_q:
            // q, q8, q_scale, batch, q_len, heads, q_pad, q_bound
            return {{T::INPUT, 0},
                    {T::INTERNAL_BUFFER, 1},
                    {T::INTERNAL_BUFFER, 2},
                    {T::SCALAR, 0},
                    {T::SCALAR, 1},
                    {T::SCALAR, 2},
                    {T::SCALAR, 3},
                    {T::INTERNAL_BUFFER, 3}};
        case SageStageKind::quantize_k:
            // k, k_mean, k8_packed, k_scale, batch, kv_len, kv_heads, kv_pad, k_bound
            return {{T::INPUT, 1},
                    {T::INTERNAL_BUFFER, 0},
                    {T::INTERNAL_BUFFER, 4},
                    {T::INTERNAL_BUFFER, 5},
                    {T::SCALAR, 0},
                    {T::SCALAR, 1},
                    {T::SCALAR, 2},
                    {T::SCALAR, 3},
                    {T::INTERNAL_BUFFER, 6}};
        case SageStageKind::attention:
            // q8, q_scale, k8_packed, k_scale, v, out, batch, q_len, kv_len, heads_q, heads_kv, q_pad, kv_pad, causal, q_bound, k_bound
            return {{T::INTERNAL_BUFFER, 1},
                    {T::INTERNAL_BUFFER, 2},
                    {T::INTERNAL_BUFFER, 4},
                    {T::INTERNAL_BUFFER, 5},
                    {T::INPUT, 2},
                    {T::OUTPUT, 0},
                    {T::SCALAR, 0},
                    {T::SCALAR, 1},
                    {T::SCALAR, 2},
                    {T::SCALAR, 3},
                    {T::SCALAR, 4},
                    {T::SCALAR, 5},
                    {T::SCALAR, 6},
                    {T::SCALAR, 7},
                    {T::INTERNAL_BUFFER, 3},
                    {T::INTERNAL_BUFFER, 6}};
        }
        OPENVINO_THROW("[GPU] ocl::sdpa::sage: unknown stage kind");
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        const auto desc = params.typed_desc<scaled_dot_product_attention>();
        const auto& info = params.get_device_info();
        const auto s = get_sage_shape(params);
        const bool is_bf16 = params.get_input_layout(ScaledDotProductAttentionInputIdx::QUERY).data_type == data_types::bf16;

        std::string opts = KernelGenerator::get_build_options(params);
        opts += " -cl-intel-256-GRF-per-thread";
        opts += " -DSAGE_HEAD_DIM=" + std::to_string(s.head_dim);
        opts += " -DSAGE_INPUT_BF16=" + std::to_string(is_bf16 ? 1 : 0);
        opts += " -DSAGE_SHAPE_CLASS=" + std::to_string(m_shape_cls);
        opts += " -DSAGE_Q_BHSD=" + std::to_string(is_bhsd_order(desc->input_q_transpose_order) ? 1 : 0);
        opts += " -DSAGE_K_BHSD=" + std::to_string(is_bhsd_order(desc->input_k_transpose_order) ? 1 : 0);
        opts += " -DSAGE_V_BHSD=" + std::to_string(is_bhsd_order(desc->input_v_transpose_order) ? 1 : 0);
        opts += " -DSAGE_OUT_BHSD=" + std::to_string(is_bhsd_order(desc->output_transpose_order) ? 1 : 0);

        opts += " -DDEVICE_MAX_COMPUTE_UNITS=" + std::to_string(info.execution_units_count);
        opts += " -DDEVICE_MAX_WORK_GROUP_SIZE=" + std::to_string(info.max_work_group_size);
        opts += " -DDEVICE_LOCAL_MEM_SIZE=" + std::to_string(info.max_local_mem_size);
        if (info.num_threads_per_eu > 0) {
            opts += " -DDEVICE_THREADS_PER_EU=" + std::to_string(info.num_threads_per_eu);
        }
        if (info.num_eus_per_sub_slice > 0) {
            opts += " -DDEVICE_EUS_PER_SUBSLICE=" + std::to_string(info.num_eus_per_sub_slice);
            if ((info.execution_units_count % info.num_eus_per_sub_slice) == 0) {
                opts += " -DDEVICE_XE_CORES=" + std::to_string(info.execution_units_count / info.num_eus_per_sub_slice);
            }
        }
        return opts;
    }

private:
    static std::string make_suffix(SageStageKind kind, size_t shape_cls) {
        switch (kind) {
        case SageStageKind::k_centre:
            return "k_centre";
        case SageStageKind::quantize_q:
            return "quantize_q_cls" + std::to_string(shape_cls);
        case SageStageKind::quantize_k:
            return "quantize_k";
        case SageStageKind::attention:
            return "attention_cls" + std::to_string(shape_cls);
        }
        return {};
    }

    [[nodiscard]] std::string kernel_name() const {
        switch (m_kind) {
        case SageStageKind::k_centre:
            return "sage_k_centre";
        case SageStageKind::quantize_q:
            return "sage_quantize_q";
        case SageStageKind::quantize_k:
            return "sage_quantize_k";
        case SageStageKind::attention:
            return "sage_attention";
        }
        return {};
    }

    [[nodiscard]] std::string kernel_selector_macro() const {
        switch (m_kind) {
        case SageStageKind::k_centre:
            return "SAGE_KERNEL_K_CENTRE";
        case SageStageKind::quantize_q:
            return "SAGE_KERNEL_QUANTIZE_Q";
        case SageStageKind::quantize_k:
            return "SAGE_KERNEL_QUANTIZE_K";
        case SageStageKind::attention:
            return "SAGE_KERNEL_ATTENTION";
        }
        return {};
    }

    SageStageKind m_kind;
    size_t m_shape_cls;
};

}  // namespace

class SDPASageImpl : public SDPAImplBase {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::SDPASageImpl)

    Stage::Ptr k_centre = make_stage<SageStageGenerator>(SageStageKind::k_centre, 0);
    std::array<Stage::Ptr, kSageShapeClasses> quantize_q = {
        make_stage<SageStageGenerator>(SageStageKind::quantize_q, 0),
        make_stage<SageStageGenerator>(SageStageKind::quantize_q, 1),
        make_stage<SageStageGenerator>(SageStageKind::quantize_q, 2),
    };
    Stage::Ptr quantize_k = make_stage<SageStageGenerator>(SageStageKind::quantize_k, 0);
    std::array<Stage::Ptr, kSageShapeClasses> attention = {
        make_stage<SageStageGenerator>(SageStageKind::attention, 0),
        make_stage<SageStageGenerator>(SageStageKind::attention, 1),
        make_stage<SageStageGenerator>(SageStageKind::attention, 2),
    };

    SDPASageImpl() : SDPAImplBase(SDPASage::get_type_info_static()) {}

    explicit SDPASageImpl(const RuntimeParams& params) : SDPASageImpl() {
        auto add = [&](Stage::Ptr& stage) {
            add_stage(stage, params);
            OPENVINO_ASSERT(has_stage(stage), "[GPU] ocl::sdpa::sage: failed to generate stage kernel for ", params.desc->id);
        };
        if (params.is_dynamic()) {
            add(k_centre);
            add(quantize_k);
            for (size_t cls = 0; cls < kSageShapeClasses; ++cls) {
                add(quantize_q[cls]);
                add(attention[cls]);
            }
        } else {
            const size_t cls = sage_shape_class(get_sage_shape(params).kv_len);
            add(k_centre);
            add(quantize_q[cls]);
            add(quantize_k);
            add(attention[cls]);
        }
    }

    void update_rt_params(const primitive_inst& instance) override {
        SDPAImplBase::update_rt_params(instance);
        for (auto& stage : _stages) {
            // Scalars (batch, q_len, kv_len, q_pad, kv_pad) are updated in update_dispatch_data_func;
            // re-bind kernel arguments whenever dispatch data changes.
            if (stage->kd.need_dispatch_data_update) {
                stage->kd.need_args_update = true;
            }
        }
    }

    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const kernel_impl_params& params) const override {
        if (!is_dynamic()) {
            return _order;
        }
        const size_t cls = sage_shape_class(get_sage_shape(params).kv_len);
        return {stage_index(k_centre), stage_index(quantize_q[cls]), stage_index(quantize_k), stage_index(attention[cls])};
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (params.is_dynamic() && (params.get_input_layout(ScaledDotProductAttentionInputIdx::QUERY).is_dynamic() ||
                                    params.get_input_layout(ScaledDotProductAttentionInputIdx::KEY).is_dynamic())) {
            return {};
        }
        const auto s = get_sage_shape(params);
        if (s.batch <= 0 || s.q_len <= 0 || s.kv_len <= 0 || s.heads_q <= 0 || s.heads_kv <= 0 || s.head_dim <= 0) {
            return {};
        }
        const size_t batch = static_cast<size_t>(s.batch);
        const size_t q_len = static_cast<size_t>(s.q_len);
        const size_t kv_len = static_cast<size_t>(s.kv_len);
        const size_t heads_q = static_cast<size_t>(s.heads_q);
        const size_t heads_kv = static_cast<size_t>(s.heads_kv);
        const size_t head_dim = static_cast<size_t>(s.head_dim);

        // Size Q scratch for 256-row padding so both QTile=128 and QTile=256 fit without reallocation.
        const size_t q_pad_alloc = ceil_div(q_len, 256) * 256;
        const size_t kv_pad = ceil_div(kv_len, 64) * 64;
        const size_t q_rows = batch * heads_q * q_pad_alloc;
        const size_t kv_rows = batch * heads_kv * kv_pad;

        return {
            BufferDescriptor(batch * heads_kv * head_dim, ov::element::f32),  // 0: k_mean
            BufferDescriptor(q_rows * head_dim, ov::element::i8),             // 1: q8
            BufferDescriptor(q_rows, ov::element::f32),                       // 2: q_scale
            BufferDescriptor(q_rows, ov::element::f32),                       // 3: q_bound
            BufferDescriptor(kv_rows * (head_dim / 4), ov::element::u32),     // 4: k8_packed
            BufferDescriptor(kv_rows, ov::element::f32),                      // 5: k_scale
            BufferDescriptor(kv_rows / 16, ov::element::f32),                 // 6: k_bound
        };
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<SDPASageImpl>(this);
    }

private:
    size_t stage_index(const Stage::Ptr& stage) const {
        for (size_t i = 0; i < _stages.size(); ++i) {
            if (_stages[i] == stage.get()) {
                return i;
            }
        }
        OPENVINO_THROW("[GPU] ocl::sdpa::sage: stage not registered");
    }
};

bool SDPASage::validate_impl(const program_node& node) const {
    const auto& config = node.get_program().get_config();
    if (!config.get_enable_sage_attention()) {
        return false;
    }

    const auto& info = node.get_program().get_engine().get_device_info();
    if (info.vendor_id != cldnn::INTEL_VENDOR_ID || info.arch < gpu_arch::xe2 || !info.supports_immad) {
        return false;
    }
    if (!info.supports_intel_subgroups || !info.supports_intel_subgroups_short || !info.supports_intel_required_subgroup_size ||
        !info.supports_work_group_collective_functions || info.max_work_group_size < 256) {
        return false;
    }
    if (std::find(info.supported_simd_sizes.begin(), info.supported_simd_sizes.end(), 16) == info.supported_simd_sizes.end()) {
        return false;
    }

    const auto desc = node.as<scaled_dot_product_attention>().get_primitive();
    if (desc->is_kv_compressed || desc->indirect_axis != -1 || desc->has_sink_input || desc->sliding_window != 0 || node.has_fused_primitives()) {
        return false;
    }

    const auto params = node.get_kernel_impl_params();
    if (sdpa_has_runtime_attn_mask_input(*params) || has_scalar_runtime_attn_mask_input(*params)) {
        return false;
    }
    if (desc->attn_mask_val.has_value() && desc->attn_mask_val.value() != 0.0f) {
        return false;
    }
    if (desc->has_scale_input && !desc->scale_val.has_value()) {
        return false;
    }

    const auto& q_layout = node.get_input_layout(ScaledDotProductAttentionInputIdx::QUERY);
    const auto& k_layout = node.get_input_layout(ScaledDotProductAttentionInputIdx::KEY);
    const auto& v_layout = node.get_input_layout(ScaledDotProductAttentionInputIdx::VALUE);
    const auto& out_layout = node.get_output_layout(0);

    if (!everyone_is(format::bfyx, q_layout.format, k_layout.format, v_layout.format, out_layout.format)) {
        return false;
    }
    if (q_layout.data_padding || k_layout.data_padding || v_layout.data_padding || out_layout.data_padding) {
        return false;
    }

    const auto dt = q_layout.data_type;
    if (!everyone_is(dt, k_layout.data_type, v_layout.data_type, out_layout.data_type)) {
        return false;
    }
    if (dt == data_types::f16) {
        if (!info.supports_fp16) {
            return false;
        }
    } else if (dt == data_types::bf16) {
        if (!info.supports_bf16) {
            return false;
        }
    } else {
        return false;
    }

    if (q_layout.get_partial_shape().size() != 4 || k_layout.get_partial_shape().size() != 4 || v_layout.get_partial_shape().size() != 4 ||
        out_layout.get_partial_shape().size() != 4) {
        return false;
    }

    if (!is_supported_order(desc->input_q_transpose_order) || !is_supported_order(desc->input_k_transpose_order) ||
        !is_supported_order(desc->input_v_transpose_order) || !is_supported_order(desc->output_transpose_order)) {
        return false;
    }

    const auto q_order = effective_order(desc->input_q_transpose_order);
    const auto k_order = effective_order(desc->input_k_transpose_order);
    const auto v_order = effective_order(desc->input_v_transpose_order);

    const int64_t q_head_size = get_head_size(q_layout, q_order);
    const int64_t k_head_size = get_head_size(k_layout, k_order);
    const int64_t v_head_size = get_head_size(v_layout, v_order);
    if ((q_head_size != 64 && q_head_size != 128) || k_head_size != q_head_size || v_head_size != q_head_size) {
        return false;
    }

    if (desc->scale_val.has_value()) {
        const float default_scale = 1.0f / std::sqrt(static_cast<float>(q_head_size));
        if (std::fabs(desc->scale_val.value() - default_scale) > 1e-5f) {
            return false;
        }
    }

    const int64_t heads_q = get_num_heads(q_layout, q_order);
    const int64_t heads_k = get_num_heads(k_layout, k_order);
    const int64_t heads_v = get_num_heads(v_layout, v_order);
    if (heads_q <= 0 || heads_k <= 0 || heads_k != heads_v || (heads_q % heads_k) != 0) {
        return false;
    }

    const int64_t batch_q = get_batch_size(q_layout, q_order);
    const int64_t batch_k = get_batch_size(k_layout, k_order);
    const int64_t batch_v = get_batch_size(v_layout, v_order);
    if (batch_q != batch_k || batch_k != batch_v) {
        return false;
    }
    if (batch_q != -1 && batch_q <= 0) {
        return false;
    }

    const int64_t q_len = get_seq_length(q_layout, q_order);
    const int64_t k_len = get_seq_length(k_layout, k_order);
    const int64_t v_len = get_seq_length(v_layout, v_order);
    if (k_len != v_len) {
        return false;
    }
    if (q_len != -1 && q_len <= 0) {
        return false;
    }
    if (k_len != -1 && k_len <= 0) {
        return false;
    }
    if (desc->is_causal && desc->causal_lower_right && q_len != -1 && k_len != -1 && k_len < q_len) {
        return false;
    }

    return true;
}

std::unique_ptr<primitive_impl> SDPASage::create_impl(const program_node& node, const RuntimeParams& params) const {
    try {
        return std::make_unique<SDPASageImpl>(params);
    } catch (const std::exception& e) {
        OPENVINO_THROW("Failed to create SDPASageImpl for ", node.id(), ": ", e.what());
    }
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::SDPASageImpl)
