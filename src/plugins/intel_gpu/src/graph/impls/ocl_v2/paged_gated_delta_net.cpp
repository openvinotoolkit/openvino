// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "paged_gated_delta_net.hpp"

#include <string_view>

#include "intel_gpu/primitives/paged_gated_delta_net.hpp"
#include "paged_gated_delta_net_jit_utils.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

size_t get_v_block_size(size_t v_head_dims) {
    // v_block_size is determined by GRF size and performance data
    return 4;
}

size_t get_vec_size(const RuntimeParams& params) {
    const auto& q_layout = params.get_input_layout(paged_gated_delta_net::QUERY);
    const auto& q_shape = q_layout.get_partial_shape();

    const size_t k_head_dims = q_shape[2].get_length();
    const size_t subgroup_size = paged_gated_delta_net_jit::get_subgroup_size(params.get_device_info().arch);

    if ((k_head_dims % 16) != 0) {
        return 1;
    }

    size_t vec_size = 1;
    switch (q_layout.data_type) {
    case ov::element::f16:
    case ov::element::bf16:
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

// intel_sub_group_block_read_us* requires 4-byte alignment (even element offset
// for 2-byte f16/bf16 types). With k_head_dims divisible by 16, every row start
// is guaranteed even unless dim 2 (head_dim) carries odd or dynamic padding.
bool is_qk_block_read_aligned(const RuntimeParams& params) {
    for (size_t idx : {paged_gated_delta_net::QUERY, paged_gated_delta_net::KEY}) {
        const auto& layout = params.get_input_layout(idx);
        if (ov::element::Type(layout.data_type).size() == 2) {
            const auto& pad = layout.data_padding;
            if (pad._dynamic_dims_mask[2] || (pad._lower_size[2] % 2) != 0 || (pad._upper_size[2] % 2) != 0) {
                return false;
            }
        }
    }
    return true;
}

// A call with few tokens per subsequence, decode included: up to 8 tokens for
// one subsequence (fitting inside a single cooperative SLM tile barrier in
// paged_gated_delta_net_short); for more subsequences, at most 8 tokens per
// subsequence on average for f32 and at most 16 otherwise.
bool is_short_call(const RuntimeParams& params) {
    const auto& q_layout = params.get_input_layout(paged_gated_delta_net::QUERY);
    const auto& q_shape = q_layout.get_partial_shape();
    const auto& seq_shape = params.get_input_layout(paged_gated_delta_net::SUBSEQUENCE_BEGINS).get_partial_shape();
    if (q_shape[0].is_dynamic() || seq_shape[0].is_dynamic() || seq_shape[0].get_length() < 2) {
        return false;
    }
    const auto tokens = q_shape[0].get_length();
    const auto sequences = seq_shape[0].get_length() - 1;
    if (sequences <= 0) {
        return true;
    }
    const int64_t per_sequence = q_layout.data_type == ov::element::f32 ? 8 : 16;
    return sequences == 1 ? tokens <= 8 : tokens <= per_sequence * sequences;
}

bool uses_short_stage(const RuntimeParams& params) {
    return is_short_call(params);
}

DispatchDataFunc make_multi_sg_dispatch_data_func() {
    return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
        OPENVINO_ASSERT(!params.is_dynamic());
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
        const size_t v_tiles = (v_head_dims + v_rows - 1) / v_rows;
        const size_t sg_per_wg = paged_gated_delta_net_jit::get_subgroups_per_wg(head_nums, v_head_dims, v_rows, dev_info);
        const size_t v_wgs = (v_tiles + sg_per_wg - 1) / sg_per_wg;

        // Place v-tile workgroups in dimension 0 and heads in dimension 1 so all
        // workgroups of a GQA key/query head pair get consecutive group IDs and
        // share L3 cachelines on the same token window across all Xe cores.
        wgs.global = {v_wgs * sg_per_wg * subgroup_size, head_nums, sequences};
        wgs.local = {sg_per_wg * subgroup_size, 1, 1};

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
        auto get_base_offset = [&read_pitch](const cldnn::layout& layout) -> int32_t {
            const auto& lower = layout.data_padding._lower_size;
            return static_cast<int32_t>(lower[0]) * read_pitch(layout, 0) +
                   static_cast<int32_t>(lower[1]) * read_pitch(layout, 1) +
                   static_cast<int32_t>(lower[2]);
        };

        kd.params.scalars.clear();
        std::vector<int32_t> scalars{
            static_cast<int32_t>(sequences),
            get_base_offset(q_layout),
            get_base_offset(k_layout),
            get_base_offset(v_layout),
            read_pitch(q_layout, 0),
            read_pitch(q_layout, 1),
            read_pitch(k_layout, 0),
            read_pitch(k_layout, 1),
            read_pitch(v_layout, 0),
            read_pitch(v_layout, 1),
        };

        for (auto v : scalars) {
            scalar_desc desc;
            desc.t = scalar_desc::Types::INT32;
            desc.v.s32 = v;
            kd.params.scalars.push_back(desc);
        }
    }};
}

class PagedGatedDeltaNetBaseGenerator : public KernelGenerator {
public:
    PagedGatedDeltaNetBaseGenerator(std::string_view kernel_name, bool force_ref_path) : KernelGenerator(kernel_name), m_force_ref_path(force_ref_path) {}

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

        for (size_t i = 0; i < 10; i++) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, static_cast<uint32_t>(i)});
        }

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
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

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = PagedGatedDeltaNetBaseGenerator::get_jit_constants(params);

        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
        const size_t k_head_dims = q_shape[2].get_length();
        const size_t v_head_nums = v_shape[1].get_length();
        const size_t v_head_dims = v_shape[2].get_length();
        const auto& dev_info = params.get_device_info();
        const size_t v_rows = paged_gated_delta_net_jit::get_v_rows_per_thread(k_head_dims, dev_info.arch);
        const size_t sg_per_wg = paged_gated_delta_net_jit::get_subgroups_per_wg(v_head_nums, v_head_dims, v_rows, dev_info);

        jit.remove("V_BLOCK_SIZE");
        jit.make("V_BLOCK_SIZE", v_rows);
        jit.make("SG_PER_WG", sg_per_wg);
        jit.make("SHORT_TILE_T", sg_per_wg);
        jit.make("ACC_WAYS", 4);
        jit.make("QK_BLOCK_ALIGNED", is_qk_block_read_aligned(params) ? 1 : 0);

        return jit;
    }

    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        auto options = PagedGatedDeltaNetBaseGenerator::get_build_options(params);
        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const size_t k_head_dims = q_shape[2].get_length();
        if (paged_gated_delta_net_jit::needs_large_grf(k_head_dims, params.get_device_info().arch)) {
            options += " -cl-intel-256-GRF-per-thread";
        }
        return options;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return make_multi_sg_dispatch_data_func();
    }
};

class PagedGatedDeltaNetOptGenerator : public PagedGatedDeltaNetBaseGenerator {
public:
    PagedGatedDeltaNetOptGenerator() : PagedGatedDeltaNetBaseGenerator("paged_gated_delta_net_opt", false) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = PagedGatedDeltaNetBaseGenerator::get_jit_constants(params);

        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const auto& v_shape = params.get_input_layout(paged_gated_delta_net::VALUE).get_partial_shape();
        const size_t k_head_dims = q_shape[2].get_length();
        const size_t v_head_nums = v_shape[1].get_length();
        const size_t v_head_dims = v_shape[2].get_length();
        const auto& dev_info = params.get_device_info();
        const size_t v_rows = paged_gated_delta_net_jit::get_v_rows_per_thread(k_head_dims, dev_info.arch);
        const size_t sg_per_wg = paged_gated_delta_net_jit::get_subgroups_per_wg(v_head_nums, v_head_dims, v_rows, dev_info);
        const size_t tile_t = paged_gated_delta_net_jit::get_opt_tile_tokens(k_head_dims, v_rows, sg_per_wg, dev_info);

        jit.remove("V_BLOCK_SIZE");
        jit.make("V_BLOCK_SIZE", v_rows);
        jit.make("SG_PER_WG", sg_per_wg);
        jit.make("TILE_T", tile_t);
        jit.make("ACC_WAYS", 4);
        jit.make("QK_BLOCK_ALIGNED", is_qk_block_read_aligned(params) ? 1 : 0);

        return jit;
    }

    // Keep standard 128-GRF mode for k_head_dims <= 128 on SIMD16 so wide GPUs
    // sustain full thread occupancy without GRF mode-switch overhead; enable
    // 256-GRF mode only when wider k_head_dims requires it.
    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        auto options = PagedGatedDeltaNetBaseGenerator::get_build_options(params);
        const auto& q_shape = params.get_input_layout(paged_gated_delta_net::QUERY).get_partial_shape();
        const size_t k_head_dims = q_shape[2].get_length();
        if (paged_gated_delta_net_jit::needs_large_grf(k_head_dims, params.get_device_info().arch)) {
            options += " -cl-intel-256-GRF-per-thread";
        }
        return options;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return make_multi_sg_dispatch_data_func();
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
};

class PagedGatedDeltaNetOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::PagedGatedDeltaNetOptImpl)

    Stage::Ptr paged_gated_delta_net = make_stage<PagedGatedDeltaNetOptGenerator>();
    Stage::Ptr paged_gated_delta_net_short = make_stage<PagedGatedDeltaNetShortGenerator>();

    PagedGatedDeltaNetOptImpl() : PrimitiveImplOCL(PagedGatedDeltaNetOpt::get_type_info_static()) {}
    PagedGatedDeltaNetOptImpl(const program_node& node, const RuntimeParams& params) : PagedGatedDeltaNetOptImpl() {
        // The general stage is always added, and added first: set_kernels() gives
        // the i-th compiled kernel to the i-th stage declared with make_stage().
        add_stage(paged_gated_delta_net, params);
        if (params.is_dynamic() || uses_short_stage(params)) {
            add_stage(paged_gated_delta_net_short, params);
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<PagedGatedDeltaNetOptImpl>(this);
    }

    // Indices in the order of make_stage().
    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const RuntimeParams& params) const override {
        return {has_stage(paged_gated_delta_net_short) && uses_short_stage(params) ? size_t{1} : size_t{0}};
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
