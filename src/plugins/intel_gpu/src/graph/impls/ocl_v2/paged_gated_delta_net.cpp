// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "paged_gated_delta_net.hpp"

#include <array>
#include <limits>
#include <string_view>

#include "intel_gpu/primitives/paged_gated_delta_net.hpp"
#include "paged_gated_delta_net_jit_utils.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

struct Seq0ScalarMeta {
    // Per-buffer usm_host scalar bypass bitmask (active only when sequences == 1):
    //   bit 0 (1):  subsequence_begins   -> seq0_token_begin, seq0_token_end
    //   bit 1 (2):  block_indices_begins -> seq0_block_begin
    //   bit 2 (4):  block_indices_begins + block_indices -> seq0_init_block, seq0_next_block
    //   bit 3 (8):  past_lens            -> seq0_past_len
    //   bit 4 (16): cache_interval       -> seq0_interval
    int32_t scalar_meta_mask = 0;
    int32_t seq0_token_begin = 0;
    int32_t seq0_token_end = 0;
    int32_t seq0_block_begin = 0;
    int32_t seq0_past_len = 0;
    int32_t seq0_interval = 0;
    int32_t seq0_init_block = -1;
    int32_t seq0_next_block = -1;

    bool operator==(const Seq0ScalarMeta& rhs) const {
        return scalar_meta_mask == rhs.scalar_meta_mask && seq0_token_begin == rhs.seq0_token_begin && seq0_token_end == rhs.seq0_token_end &&
               seq0_block_begin == rhs.seq0_block_begin && seq0_past_len == rhs.seq0_past_len && seq0_interval == rhs.seq0_interval &&
               seq0_init_block == rhs.seq0_init_block && seq0_next_block == rhs.seq0_next_block;
    }

    bool operator!=(const Seq0ScalarMeta& rhs) const {
        return !(*this == rhs);
    }
};

struct PagedGatedDeltaNetRuntimeParams : public ImplRuntimeParams {
    Seq0ScalarMeta meta{};
    std::vector<size_t> last_exec_stages{};
};

Seq0ScalarMeta extract_gdn_seq0_meta(const cldnn::primitive_inst& instance) {
    Seq0ScalarMeta out{};
    const auto* params = instance.get_impl_params();
    if (params == nullptr || params->input_layouts.size() <= paged_gated_delta_net::CACHE_INTERVAL) {
        return out;
    }

    const auto& subseq_layout = params->input_layouts[paged_gated_delta_net::SUBSEQUENCE_BEGINS];
    const auto& blk_idx_layout = params->input_layouts[paged_gated_delta_net::BLOCK_INDICES];
    const auto& blk_beg_layout = params->input_layouts[paged_gated_delta_net::BLOCK_INDICES_BEGINS];
    const auto& past_layout = params->input_layouts[paged_gated_delta_net::PAST_LENS];
    const auto& cint_layout = params->input_layouts[paged_gated_delta_net::CACHE_INTERVAL];

    // Single-sequence check: subsequence_begins has exactly 2 elements [token_begin, token_end].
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
    const auto* subseq_ptr = get_usm_host_i32_ptr(paged_gated_delta_net::SUBSEQUENCE_BEGINS, subseq_layout, 2, dummy_cap);
    const auto* blk_idx_ptr = get_usm_host_i32_ptr(paged_gated_delta_net::BLOCK_INDICES, blk_idx_layout, 0, blk_idx_cap);
    const auto* blk_beg_ptr = get_usm_host_i32_ptr(paged_gated_delta_net::BLOCK_INDICES_BEGINS, blk_beg_layout, 2, dummy_cap);
    const auto* past_ptr = get_usm_host_i32_ptr(paged_gated_delta_net::PAST_LENS, past_layout, 1, dummy_cap);
    const auto* cint_ptr = get_usm_host_i32_ptr(paged_gated_delta_net::CACHE_INTERVAL, cint_layout, 1, dummy_cap);

    if (subseq_ptr != nullptr) {
        out.seq0_token_begin = subseq_ptr[0];
        out.seq0_token_end = subseq_ptr[1];
        out.scalar_meta_mask |= (1 << 0);
    }

    if (blk_beg_ptr != nullptr) {
        const int32_t s_blk_begin = blk_beg_ptr[0];
        const int32_t s_blk_end = blk_beg_ptr[1];
        const int32_t blk_span = s_blk_end - s_blk_begin;
        out.seq0_block_begin = s_blk_begin;
        out.scalar_meta_mask |= (1 << 1);

        if (blk_idx_ptr != nullptr && blk_span >= 2 && s_blk_begin >= 0 && static_cast<size_t>(s_blk_begin + 1) < blk_idx_cap) {
            const int32_t s_init_blk = blk_idx_ptr[s_blk_begin];
            const int32_t s_next_blk = blk_idx_ptr[s_blk_begin + 1];
            if (s_init_blk >= 0 && s_next_blk >= 0) {
                out.seq0_init_block = s_init_blk;
                out.seq0_next_block = s_next_blk;
                out.scalar_meta_mask |= (1 << 2);
            }
        }
    }

    if (past_ptr != nullptr) {
        out.seq0_past_len = past_ptr[0];
        out.scalar_meta_mask |= (1 << 3);
    }

    if (cint_ptr != nullptr) {
        out.seq0_interval = cint_ptr[0];
        out.scalar_meta_mask |= (1 << 4);
    }

    return out;
}

void append_seq0_scalars(std::vector<int32_t>& scalars, const ImplRuntimeParams* rt_params) {
    const Seq0ScalarMeta meta =
        (rt_params != nullptr) ? static_cast<const PagedGatedDeltaNetRuntimeParams*>(rt_params)->meta : Seq0ScalarMeta{};
    scalars.push_back(meta.scalar_meta_mask);
    scalars.push_back(meta.seq0_token_begin);
    scalars.push_back(meta.seq0_token_end);
    scalars.push_back(meta.seq0_block_begin);
    scalars.push_back(meta.seq0_past_len);
    scalars.push_back(meta.seq0_interval);
    scalars.push_back(meta.seq0_init_block);
    scalars.push_back(meta.seq0_next_block);
}

size_t get_v_block_size(size_t v_head_dims) {
    // v_block_size is determined by GRF size and performance data
    return 4;
}

size_t get_vec_size(const RuntimeParams& params) {
    const auto& q_layout = params.get_input_layout(paged_gated_delta_net::QUERY);
    const auto& q_shape = q_layout.get_partial_shape();
    const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();

    const size_t k_head_dims = q_shape[2].get_length();
    const size_t v_head_dims = v_shape[2].get_length();
    const size_t subgroup_size = paged_gated_delta_net_jit::get_subgroup_size(params.get_device_info().arch);

    if ((k_head_dims % 16) != 0 || (v_head_dims % 16) != 0) {
        return 1;
    }

    size_t vec_size = 1;
    switch (q_layout.data_type) {
    case ov::element::f16:
    case ov::element::bf16:
        vec_size = 8;
        break;
    case ov::element::f32:
        vec_size = 8;
        break;
    default:
        vec_size = 1;
        break;
    }

    while (vec_size > 1 && ((k_head_dims % (subgroup_size * vec_size)) != 0)) {
        vec_size /= 2;
    }

    return vec_size;
}

// A call with few tokens per subsequence, decode included: up to 4 tokens for
// one subsequence; for more, at most 8 tokens per subsequence on average for an
// f32 query and at most 16 otherwise. The host sees only the totals, so the
// average stands for the lengths.
//
// NOTE: The thresholds are deliberately powers of 2. They were chosen on Panther
// Lake at (k_head_dims, v_head_dims) = (128, 128) with 16 key and 32 value
// heads, in f16 and in f32 alike from the crossovers measured with one and
// with two subsequences, and serve the other head sizes as well.
// TODO: Consider retuning these thresholds for other devices, other (K, V) head
// sizes and other numbers of subsequences.
// Xe cores: the slices times the sub-slices per slice, or 0 where the driver
// does not report them.
size_t get_xe_core_count(const cldnn::device_info& info) {
    return paged_gated_delta_net_jit::get_xe_core_count(info);
}

bool is_short_call(const RuntimeParams& params) {
    const auto& q_layout = params.get_input_layout(paged_gated_delta_net::QUERY);
    const auto& q_shape = q_layout.get_partial_shape();
    const auto& seq_shape = params.get_input_layout(paged_gated_delta_net::SUBSEQUENCE_BEGINS).get_partial_shape();
    if (q_shape[0].is_dynamic() || seq_shape[0].is_dynamic() || seq_shape[0].get_length() < 2) {
        return false;
    }
    const auto tokens = q_shape[0].get_length();
    const auto sequences = seq_shape[0].get_length() - 1;
    const int64_t per_sequence = q_layout.data_type == ov::element::f32 ? 8 : 16;
    const auto& info = params.get_device_info();
    if (info.arch >= cldnn::gpu_arch::xe3p) {
        const int64_t single_seq_limit =
            (info.dev_type == cldnn::device_type::discrete_gpu || get_xe_core_count(info) > 20) ? per_sequence : 4;
        return sequences == 1 ? tokens <= single_seq_limit : tokens <= per_sequence * sequences;
    }
    return sequences == 1 ? tokens <= 4 : tokens <= per_sequence * sequences;
}

// On Xe3p, multi-token prefill uses the 2-stage fused WY BT=32 XMX pipeline (for
// single-sequence f16 with Dk <= 128 and tokens >= 64) or the pipelined FP32
// general stage with usm_host scalar metadata bypass.
bool uses_short_stage(const RuntimeParams& params) {
    const auto& info = params.get_device_info();
    if (info.arch >= cldnn::gpu_arch::xe3p &&
        (info.dev_type == cldnn::device_type::discrete_gpu || info.supports_immad || get_xe_core_count(info) <= 20)) {
        return is_short_call(params);
    }
    return get_xe_core_count(info) > 20 || is_short_call(params);
}

enum WyBufIdx : uint32_t {
    WY_BUF_W = 0,
    WY_BUF_U = 1,
    WY_BUF_K_NORM = 2,
    WY_BUF_Q_GAMMA = 3,
    WY_BUF_M_QK = 4,
    WY_BUF_GAMMA = 5,
};

constexpr size_t wy_chunk_size = 32;
constexpr size_t wy_gamma_stride = 168;

bool supports_wy_xmx(const RuntimeParams& params) {
    const auto& dev_info = params.get_device_info();
    const size_t subgroup_size = paged_gated_delta_net_jit::get_subgroup_size(dev_info.arch);
    // wy_prep uses ~19.5 KiB SLM (LWS=64) and wy_state_out_fused uses ~30.9 KiB SLM (LWS=128, 256 GRF).
    const bool has_wy_hw_resources =
        dev_info.max_local_mem_size >= 32 * 1024 && dev_info.max_work_group_size >= 128 &&
        (dev_info.dev_type == cldnn::device_type::discrete_gpu || get_xe_core_count(dev_info) >= 8);
    if (dev_info.arch < cldnn::gpu_arch::xe3p || !dev_info.supports_immad || subgroup_size != 16 || !has_wy_hw_resources) {
        return false;
    }

    const auto& q_layout = params.get_input_layout(paged_gated_delta_net::QUERY);
    const auto& k_layout = params.get_input_layout(paged_gated_delta_net::KEY);
    const auto& v_layout = params.get_input_layout(paged_gated_delta_net::VALUE);
    const auto& state_layout = params.get_input_layout(paged_gated_delta_net::RECURRENT_STATE_TABLE);
    const auto& out_layout = params.get_output_layout(0);

    if (q_layout.data_type != ov::element::f16 || k_layout.data_type != ov::element::f16 || v_layout.data_type != ov::element::f16 ||
        state_layout.data_type != ov::element::f16 || out_layout.data_type != ov::element::f16) {
        return false;
    }

    const auto& q_shape = q_layout.get_partial_shape();
    const auto& v_shape = v_layout.get_partial_shape();
    if (!q_shape[1].is_static() || !q_shape[2].is_static() || !v_shape[1].is_static() || !v_shape[2].is_static()) {
        return false;
    }

    const size_t k_head_nums = q_shape[1].get_length();
    const size_t k_head_dims = q_shape[2].get_length();
    const size_t v_head_nums = v_shape[1].get_length();
    const size_t v_head_dims = v_shape[2].get_length();
    if (k_head_nums == 0 || v_head_nums == 0 || (v_head_nums % k_head_nums) != 0) {
        return false;
    }

    return (k_head_dims % 16 == 0) && (k_head_dims > 0) && (k_head_dims <= 128) && (v_head_dims % 16 == 0) && (v_head_dims > 0);
}

bool uses_wy_xmx(const RuntimeParams& params) {
    if (params.is_dynamic() || !supports_wy_xmx(params)) {
        return false;
    }

    const auto& q_layout = params.get_input_layout(paged_gated_delta_net::QUERY);
    const auto& k_layout = params.get_input_layout(paged_gated_delta_net::KEY);
    const auto& v_layout = params.get_input_layout(paged_gated_delta_net::VALUE);
    const auto& state_layout = params.get_input_layout(paged_gated_delta_net::RECURRENT_STATE_TABLE);
    const auto& gate_layout = params.get_input_layout(paged_gated_delta_net::GATE);
    const auto& beta_layout = params.get_input_layout(paged_gated_delta_net::BETA);
    const auto& out_layout = params.get_output_layout(0);

    if (state_layout.data_padding || gate_layout.data_padding || beta_layout.data_padding || out_layout.data_padding) {
        return false;
    }

    auto has_only_head_pad = [](const cldnn::layout& l) {
        if (!l.data_padding) {
            return true;
        }
        const auto& lo = l.data_padding._lower_size;
        const auto& hi = l.data_padding._upper_size;
        const bool lo_ok = (lo.empty() || lo[0] == 0) && (lo.size() <= 2 || lo[2] == 0);
        const bool hi_ok = (hi.size() <= 2 || hi[2] == 0);
        return lo_ok && hi_ok;
    };
    if (!has_only_head_pad(q_layout) || !has_only_head_pad(k_layout) || !has_only_head_pad(v_layout)) {
        return false;
    }

    const auto& q_shape = q_layout.get_partial_shape();
    const auto& seq_shape = params.get_input_layout(paged_gated_delta_net::SUBSEQUENCE_BEGINS).get_partial_shape();
    if (!q_shape[0].is_static() || !seq_shape[0].is_static() || seq_shape[0].get_length() != 2) {
        return false;
    }

    const auto tokens = q_shape[0].get_length();
    return tokens >= 64;
}

void push_s32_scalars(KernelData& kd, const std::vector<int32_t>& scalars) {
    kd.params.scalars.clear();
    kd.params.scalars.reserve(scalars.size());
    for (auto v : scalars) {
        scalar_desc desc;
        desc.t = scalar_desc::Types::INT32;
        desc.v.s32 = v;
        kd.params.scalars.push_back(desc);
    }
}

class PagedGatedDeltaNetBaseGenerator : public KernelGenerator {
public:
    PagedGatedDeltaNetBaseGenerator(std::string_view kernel_name, bool force_ref_path, std::string_view stage_suffix = "")
        : KernelGenerator(kernel_name, stage_suffix),
          m_force_ref_path(force_ref_path) {}

protected:
    bool m_force_ref_path = false;

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<paged_gated_delta_net>();

        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();

        const size_t k_head_nums = q_shape[1].get_length();
        const size_t k_head_dims = q_shape[2].get_length();
        const size_t v_head_nums = v_shape[1].get_length();
        const size_t v_head_dims = v_shape[2].get_length();
        const float scale_factor = 1.0F / std::sqrt(static_cast<float>(k_head_dims));

        jit.make("K_HEAD_NUM", k_head_nums);
        jit.make("V_HEAD_NUM", v_head_nums);
        jit.make("K_HEAD_DIM", k_head_dims);
        jit.make("V_HEAD_DIM", v_head_dims);
        jit.make("V_BLOCK_SIZE", get_v_block_size(v_head_dims));
        jit.make("SUBGROUP_SIZE", paged_gated_delta_net_jit::get_subgroup_size(params.get_device_info().arch));
        jit.make("K_VEC_SIZE", m_force_ref_path ? 1 : get_vec_size(params));
        jit.make("FUSE_QK_L2NORM", desc->use_qk_l2norm ? 1 : 0);
        jit.make("Q_L2_NORM_EPS", desc->q_l2_norm_eps);
        jit.make("K_L2_NORM_EPS", desc->k_l2_norm_eps);
        jit.make("SCALE_FACTOR", scale_factor);

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        for (uint32_t i = 0; i < params.input_layouts.size(); i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        const size_t num_scalars = m_force_ref_path ? 10 : 18;
        for (size_t i = 0; i < num_scalars; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, static_cast<uint32_t>(i)});
        }

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        const bool force_ref_path = m_force_ref_path;
        return DispatchDataFunc{[force_ref_path](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
            const auto& seq_shape = params.get_input_layout(paged_gated_delta_net::SUBSEQUENCE_BEGINS).get_partial_shape();

            const size_t sequences = seq_shape[0].get_length() > 0 ? seq_shape[0].get_length() - 1 : 0;
            const size_t head_nums = v_shape[1].get_length();
            const size_t v_head_dims = v_shape[2].get_length();
            const size_t current_v_block_size = get_v_block_size(v_head_dims);
            const size_t v_blocks = (v_head_dims + current_v_block_size - 1) / current_v_block_size;
            const size_t subgroup_size = paged_gated_delta_net_jit::get_subgroup_size(params.get_device_info().arch);

            auto get_head_offset = [](const cldnn::layout& layout, size_t head_dim_idx) {
                const auto& lower_pads = layout.data_padding._lower_size;
                return lower_pads.size() > head_dim_idx ? lower_pads[head_dim_idx] : 0;
            };

            const auto& q_layout = params.input_layouts[paged_gated_delta_net::QUERY];
            const auto& k_layout = params.input_layouts[paged_gated_delta_net::KEY];
            const auto& v_layout = params.input_layouts[paged_gated_delta_net::VALUE];
            auto read_pitch = [](const cldnn::layout& layout, size_t idx) -> int32_t {
                const auto& pitches = layout.get_pitches();
                if (idx < pitches.size()) {
                    return static_cast<int32_t>(pitches[idx]);
                }
                return 1;
            };

            const int32_t q_token_stride = read_pitch(q_layout, 0);
            const int32_t q_head_stride = read_pitch(q_layout, 1);
            const int32_t k_token_stride = read_pitch(k_layout, 0);
            const int32_t k_head_stride = read_pitch(k_layout, 1);
            const int32_t v_token_stride = read_pitch(v_layout, 0);
            const int32_t v_head_stride = read_pitch(v_layout, 1);

            const int32_t query_head_offset = static_cast<int32_t>(get_head_offset(q_layout, 1));
            const int32_t key_head_offset = static_cast<int32_t>(get_head_offset(k_layout, 1));
            const int32_t value_head_offset = static_cast<int32_t>(get_head_offset(v_layout, 1));

            wgs.global = {sequences, head_nums, v_blocks * subgroup_size};
            wgs.local = {1, 1, subgroup_size};

            kd.params.scalars.clear();
            std::vector<int32_t> scalars{
                static_cast<int32_t>(sequences),
                query_head_offset,
                key_head_offset,
                value_head_offset,
                q_token_stride,
                q_head_stride,
                k_token_stride,
                k_head_stride,
                v_token_stride,
                v_head_stride,
            };
            if (!force_ref_path) {
                append_seq0_scalars(scalars, rt_params);
            }

            for (auto v : scalars) {
                scalar_desc desc;
                desc.t = scalar_desc::Types::INT32;
                desc.v.s32 = v;
                kd.params.scalars.push_back(desc);
            }
        }};
    }
};

class PagedGatedDeltaNetRefGenerator : public PagedGatedDeltaNetBaseGenerator {
public:
    PagedGatedDeltaNetRefGenerator() : PagedGatedDeltaNetBaseGenerator("paged_gated_delta_net_ref", true) {}
};

class PagedGatedDeltaNetShortGenerator : public PagedGatedDeltaNetBaseGenerator {
public:
    PagedGatedDeltaNetShortGenerator() : PagedGatedDeltaNetBaseGenerator("paged_gated_delta_net_short", false) {}
};

class PagedGatedDeltaNetOptGenerator : public PagedGatedDeltaNetBaseGenerator {
public:
    PagedGatedDeltaNetOptGenerator() : PagedGatedDeltaNetBaseGenerator("paged_gated_delta_net_opt", false) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = PagedGatedDeltaNetBaseGenerator::get_jit_constants(params);

        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const size_t k_head_dims = q_shape[2].get_length();
        const auto& dev_info = params.get_device_info();
        const bool d_on_lanes = paged_gated_delta_net_jit::uses_d_on_lanes(k_head_dims, dev_info.arch);
        // NOTE: For k_head_dims > 128, where the tiling is always d-on-lanes, every
        // call runs the plain token loop with one accumulator chain and no
        // prefetch, instead of the staged loop with 4 chains and an 8-token
        // prefetch. Tested on Panther Lake at (256, 256), f16 and f32, where the
        // staged loop is faster on some very long subsequences and on some calls
        // with many subsequences.
        const bool plain_loop = k_head_dims > 128;

        jit.make("D_LANES", d_on_lanes ? 1 : 0);
        jit.remove("V_BLOCK_SIZE");
        jit.make("V_BLOCK_SIZE", paged_gated_delta_net_jit::get_v_rows_per_thread(k_head_dims, dev_info.arch));
        jit.make("PLAIN_TOKEN_LOOP", plain_loop ? 1 : 0);

        // Independent accumulator chains in the two dot products over the k axis.
        jit.make("ACC_WAYS", plain_loop ? 1 : 4);

        // Prefetch distance in tokens.
        jit.make("PF_AHEAD", plain_loop ? 0 : 8);

        jit.make("OCL_REQD_WG", d_on_lanes ? 1 : 0);

        return jit;
    }

    // The state lives in registers, so the kernel is built for the large
    // register file where the target has one.
    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        auto options = PagedGatedDeltaNetBaseGenerator::get_build_options(params);
        if (paged_gated_delta_net_jit::supports_large_grf(params.get_device_info().arch)) {
            options += " -cl-intel-256-GRF-per-thread";
        }
        return options;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
            const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
            const auto& seq_shape = params.get_input_layout(paged_gated_delta_net::SUBSEQUENCE_BEGINS).get_partial_shape();

            const size_t sequences = seq_shape[0].get_length() > 0 ? seq_shape[0].get_length() - 1 : 0;
            const size_t head_nums = v_shape[1].get_length();
            const size_t k_head_dims = q_shape[2].get_length();
            const size_t v_head_dims = v_shape[2].get_length();
            const auto& dev_info = params.get_device_info();
            const size_t subgroup_size = paged_gated_delta_net_jit::get_subgroup_size(dev_info.arch);

            const size_t v_rows = paged_gated_delta_net_jit::get_v_rows_per_thread(k_head_dims, dev_info.arch);
            const size_t v_tiles = v_head_dims / v_rows;
            // The tile axis goes in dimension 0, so that the tiles of one head,
            // which read the same q and k rows, have consecutive group ids.
            wgs.global = {v_tiles * subgroup_size, head_nums, sequences};
            wgs.local = {subgroup_size, 1, 1};

            auto get_head_offset = [](const cldnn::layout& layout, size_t head_dim_idx) {
                const auto& lower_pads = layout.data_padding._lower_size;
                return lower_pads.size() > head_dim_idx ? lower_pads[head_dim_idx] : 0;
            };

            const auto& q_layout = params.input_layouts[paged_gated_delta_net::QUERY];
            const auto& k_layout = params.input_layouts[paged_gated_delta_net::KEY];
            const auto& v_layout = params.input_layouts[paged_gated_delta_net::VALUE];
            auto read_pitch = [](const cldnn::layout& layout, size_t idx) -> int32_t {
                const auto& pitches = layout.get_pitches();
                if (idx < pitches.size()) {
                    return static_cast<int32_t>(pitches[idx]);
                }
                return 1;
            };

            std::vector<int32_t> scalars{
                static_cast<int32_t>(sequences),
                static_cast<int32_t>(get_head_offset(q_layout, 1)),
                static_cast<int32_t>(get_head_offset(k_layout, 1)),
                static_cast<int32_t>(get_head_offset(v_layout, 1)),
                read_pitch(q_layout, 0),
                read_pitch(q_layout, 1),
                read_pitch(k_layout, 0),
                read_pitch(k_layout, 1),
                read_pitch(v_layout, 0),
                read_pitch(v_layout, 1),
            };
            append_seq0_scalars(scalars, rt_params);
            push_s32_scalars(kd, scalars);
        }};
    }
};

class PagedGatedDeltaNetWyBaseGenerator : public PagedGatedDeltaNetBaseGenerator {
public:
    PagedGatedDeltaNetWyBaseGenerator(std::string_view stage_suffix, int wy_stage)
        : PagedGatedDeltaNetBaseGenerator("paged_gated_delta_net_wy", false, stage_suffix),
          m_wy_stage(wy_stage) {}

protected:
    int m_wy_stage = 0;

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = PagedGatedDeltaNetBaseGenerator::get_jit_constants(params);
        jit.make("WY_STAGE", m_wy_stage);
        jit.make("WY_GAMMA_STRIDE", wy_gamma_stride);
        return jit;
    }
};

class PagedGatedDeltaNetWyPrepGenerator : public PagedGatedDeltaNetWyBaseGenerator {
public:
    PagedGatedDeltaNetWyPrepGenerator() : PagedGatedDeltaNetWyBaseGenerator("prep", 0) {}

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        for (uint32_t idx : {paged_gated_delta_net::QUERY,
                             paged_gated_delta_net::KEY,
                             paged_gated_delta_net::VALUE,
                             paged_gated_delta_net::GATE,
                             paged_gated_delta_net::BETA,
                             paged_gated_delta_net::SUBSEQUENCE_BEGINS}) {
            args.push_back({ArgumentDescriptor::Types::INPUT, idx});
        }
        for (uint32_t buf : {WY_BUF_W, WY_BUF_U, WY_BUF_K_NORM, WY_BUF_Q_GAMMA, WY_BUF_M_QK, WY_BUF_GAMMA}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, buf});
        }
        for (uint32_t i = 0; i < 12; ++i) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            if (params.is_dynamic()) {
                return;
            }
            const auto& q_layout = params.input_layouts[paged_gated_delta_net::QUERY];
            const auto& k_layout = params.input_layouts[paged_gated_delta_net::KEY];
            const auto& v_layout = params.input_layouts[paged_gated_delta_net::VALUE];
            const size_t tokens = std::max<size_t>(1, q_layout.get_partial_shape()[0].get_length());
            const size_t v_head_nums = v_layout.get_partial_shape()[1].get_length();
            const size_t num_chunks = cldnn::ceil_div(tokens, wy_chunk_size);

            kd.params.workGroups.local = {16, 4, 1};
            kd.params.workGroups.global = {16, 4 * v_head_nums, num_chunks};

            auto get_head_offset = [](const cldnn::layout& layout, size_t head_dim_idx) -> int32_t {
                const auto& lower_pads = layout.data_padding._lower_size;
                return lower_pads.size() > head_dim_idx ? static_cast<int32_t>(lower_pads[head_dim_idx]) : 0;
            };
            auto read_pitch = [](const cldnn::layout& layout, size_t idx) -> int32_t {
                const auto& pitches = layout.get_pitches();
                return idx < pitches.size() ? static_cast<int32_t>(pitches[idx]) : 1;
            };

            const Seq0ScalarMeta meta =
                (rt_params != nullptr) ? static_cast<const PagedGatedDeltaNetRuntimeParams*>(rt_params)->meta : Seq0ScalarMeta{};

            push_s32_scalars(kd,
                             {
                                 get_head_offset(q_layout, 1),
                                 get_head_offset(k_layout, 1),
                                 get_head_offset(v_layout, 1),
                                 read_pitch(q_layout, 0),
                                 read_pitch(q_layout, 1),
                                 read_pitch(k_layout, 0),
                                 read_pitch(k_layout, 1),
                                 read_pitch(v_layout, 0),
                                 read_pitch(v_layout, 1),
                                 meta.scalar_meta_mask,
                                 meta.seq0_token_begin,
                                 meta.seq0_token_end,
                             });
        }};
    }
};

class PagedGatedDeltaNetWyStateOutFusedGenerator : public PagedGatedDeltaNetWyBaseGenerator {
public:
    PagedGatedDeltaNetWyStateOutFusedGenerator() : PagedGatedDeltaNetWyBaseGenerator("state_out_fused", 1) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = PagedGatedDeltaNetWyBaseGenerator::get_jit_constants(params);
        const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
        const size_t v_head_dims = v_shape[2].get_length();
        const size_t sg_num = ((v_head_dims % 64) == 0) ? 8 : (((v_head_dims % 32) == 0) ? 4 : 2);
        jit.make("WY_STATE_SG_NUM", sg_num);
        return jit;
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        auto options = PagedGatedDeltaNetWyBaseGenerator::get_build_options(params);
        if (paged_gated_delta_net_jit::supports_large_grf(params.get_device_info().arch)) {
            options += " -cl-intel-256-GRF-per-thread";
        }
        return options;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        Arguments args;
        for (uint32_t idx : {paged_gated_delta_net::RECURRENT_STATE_TABLE,
                             paged_gated_delta_net::SUBSEQUENCE_BEGINS,
                             paged_gated_delta_net::BLOCK_INDICES,
                             paged_gated_delta_net::BLOCK_INDICES_BEGINS,
                             paged_gated_delta_net::PAST_LENS,
                             paged_gated_delta_net::CACHE_INTERVAL}) {
            args.push_back({ArgumentDescriptor::Types::INPUT, idx});
        }
        for (uint32_t buf : {WY_BUF_W, WY_BUF_U, WY_BUF_K_NORM, WY_BUF_Q_GAMMA, WY_BUF_M_QK, WY_BUF_GAMMA}) {
            args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, buf});
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        for (uint32_t i = 0; i < 8; ++i) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            if (params.is_dynamic()) {
                return;
            }
            const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
            const size_t v_head_nums = v_shape[1].get_length();
            const size_t v_head_dims = v_shape[2].get_length();
            const size_t sg_num = ((v_head_dims % 64) == 0) ? 8 : (((v_head_dims % 32) == 0) ? 4 : 2);

            kd.params.workGroups.local = {16, sg_num, 1};
            kd.params.workGroups.global = {16, v_head_dims / 8, v_head_nums};

            std::vector<int32_t> scalars;
            scalars.reserve(8);
            append_seq0_scalars(scalars, rt_params);
            push_s32_scalars(kd, scalars);
        }};
    }
};

class PagedGatedDeltaNetRefImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::PagedGatedDeltaNetRefImpl)

    Stage::Ptr paged_gated_delta_net = make_stage<PagedGatedDeltaNetRefGenerator>();

    PagedGatedDeltaNetRefImpl() : PrimitiveImplOCL(PagedGatedDeltaNetRef::get_type_info_static()) {}
    PagedGatedDeltaNetRefImpl(const program_node& node, const RuntimeParams& params) : PagedGatedDeltaNetRefImpl() {
        add_stage(paged_gated_delta_net, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<PagedGatedDeltaNetRefImpl>(this);
    }

    void update(cldnn::primitive_inst&, const RuntimeParams&) override {}
};

class PagedGatedDeltaNetOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::PagedGatedDeltaNetOptImpl)

    enum StageIdx : size_t {
        STAGE_OPT = 0,
        STAGE_SHORT = 1,
        STAGE_WY_PREP = 2,
        STAGE_WY_STATE_OUT = 3,
    };

    Stage::Ptr paged_gated_delta_net = make_stage<PagedGatedDeltaNetOptGenerator>();
    Stage::Ptr paged_gated_delta_net_short = make_stage<PagedGatedDeltaNetShortGenerator>();
    Stage::Ptr pgdn_wy_prep = make_stage<PagedGatedDeltaNetWyPrepGenerator>();
    Stage::Ptr pgdn_wy_state_out_fused = make_stage<PagedGatedDeltaNetWyStateOutFusedGenerator>();

    PagedGatedDeltaNetOptImpl() : PrimitiveImplOCL(PagedGatedDeltaNetOpt::get_type_info_static()) {}
    PagedGatedDeltaNetOptImpl(const program_node& /*node*/, const RuntimeParams& params) : PagedGatedDeltaNetOptImpl() {
        if (params.is_dynamic()) {
            add_stage(paged_gated_delta_net, params);
            add_stage(paged_gated_delta_net_short, params);
            if (supports_wy_xmx(params)) {
                add_stage(pgdn_wy_prep, params);
                add_stage(pgdn_wy_state_out_fused, params);
            }
        } else if (uses_short_stage(params)) {
            add_stage(paged_gated_delta_net_short, params);
        } else if (supports_wy_xmx(params) && uses_wy_xmx(params)) {
            add_stage(pgdn_wy_prep, params);
            add_stage(pgdn_wy_state_out_fused, params);
        } else {
            add_stage(paged_gated_delta_net, params);
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<PagedGatedDeltaNetOptImpl>(this);
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (!has_stage(pgdn_wy_prep)) {
            return {};
        }

        if (!uses_wy_xmx(params)) {
            return {
                BufferDescriptor{1, ov::element::f16},
                BufferDescriptor{1, ov::element::f16},
                BufferDescriptor{1, ov::element::f16},
                BufferDescriptor{1, ov::element::f16},
                BufferDescriptor{1, ov::element::f16},
                BufferDescriptor{1, ov::element::f32},
            };
        }

        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
        const size_t tokens = std::max<size_t>(1, q_shape[0].get_length());
        const size_t k_head_nums = q_shape[1].get_length();
        const size_t k_head_dims = q_shape[2].get_length();
        const size_t v_head_nums = v_shape[1].get_length();
        const size_t v_head_dims = v_shape[2].get_length();
        const size_t num_chunks = cldnn::ceil_div(tokens, wy_chunk_size);
        const size_t t_pad = num_chunks * wy_chunk_size;

        return {
            BufferDescriptor{t_pad * v_head_nums * k_head_dims, ov::element::f16},
            BufferDescriptor{t_pad * v_head_nums * v_head_dims, ov::element::f16},
            BufferDescriptor{t_pad * k_head_nums * k_head_dims, ov::element::f16},
            BufferDescriptor{t_pad * v_head_nums * k_head_dims, ov::element::f16},
            BufferDescriptor{num_chunks * v_head_nums * wy_chunk_size * wy_chunk_size, ov::element::f16},
            BufferDescriptor{num_chunks * v_head_nums * wy_gamma_stride, ov::element::f32},
        };
    }

    // Indices in the order of make_stage().
    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const RuntimeParams& params) const override {
        if (has_stage(paged_gated_delta_net_short) && uses_short_stage(params)) {
            return {STAGE_SHORT};
        }
        if (has_stage(pgdn_wy_prep) && uses_wy_xmx(params)) {
            return {STAGE_WY_PREP, STAGE_WY_STATE_OUT};
        }
        return {STAGE_OPT};
    }

    void update(cldnn::primitive_inst& inst, const RuntimeParams& /*impl_params*/) override {
        update_rt_params(inst);
    }

    void update_rt_params(const cldnn::primitive_inst& instance) override {
        std::array<bool, 4> pending_dispatch{};
        std::array<bool, 4> pending_args{};
        for (size_t i = 0; i < _stages.size() && i < pending_dispatch.size(); ++i) {
            pending_dispatch[i] = _stages[i]->kd.need_dispatch_data_update;
            pending_args[i] = _stages[i]->kd.need_args_update;
        }
        update_stages_flags(instance);
        for (size_t i = 0; i < _stages.size() && i < pending_dispatch.size(); ++i) {
            _stages[i]->kd.need_dispatch_data_update = _stages[i]->kd.need_dispatch_data_update || pending_dispatch[i];
            _stages[i]->kd.need_args_update = _stages[i]->kd.need_args_update || pending_args[i];
        }
        if (m_rt_params == nullptr) {
            m_rt_params = std::make_unique<PagedGatedDeltaNetRuntimeParams>();
        }
        auto* rt_params = static_cast<PagedGatedDeltaNetRuntimeParams*>(m_rt_params.get());

        const auto exec_stages = get_stages_execution_order(*instance.get_impl_params());
        const auto cur_meta = extract_gdn_seq0_meta(instance);

        if (cur_meta != rt_params->meta) {
            rt_params->meta = cur_meta;
            for (auto* stg : _stages) {
                stg->kd.need_dispatch_data_update = true;
                stg->kd.need_args_update = true;
            }
        }

        if (exec_stages != rt_params->last_exec_stages) {
            rt_params->last_exec_stages = exec_stages;
            for (size_t idx : exec_stages) {
                _stages[idx]->kd.need_dispatch_data_update = true;
                _stages[idx]->kd.need_args_update = true;
            }
        } else {
            for (size_t idx : exec_stages) {
                if (_stages[idx]->kd.need_dispatch_data_update) {
                    _stages[idx]->kd.need_args_update = true;
                }
            }
        }
    }
};

}  // namespace

std::unique_ptr<primitive_impl> PagedGatedDeltaNetRef::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<paged_gated_delta_net>());
    return std::make_unique<PagedGatedDeltaNetRefImpl>(node, params);
}

std::unique_ptr<primitive_impl> PagedGatedDeltaNetOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<paged_gated_delta_net>());
    return std::make_unique<PagedGatedDeltaNetOptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::paged_gated_delta_net)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::PagedGatedDeltaNetRefImpl)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::PagedGatedDeltaNetOptImpl)
