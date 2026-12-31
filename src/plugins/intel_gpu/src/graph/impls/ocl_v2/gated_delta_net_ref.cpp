// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gated_delta_net_ref.hpp"

#include <algorithm>

#include "intel_gpu/primitives/gated_delta_net.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t v_block_size = 4;
// Tokens that a work group of the opt stage reads and shares at a time.
constexpr size_t token_batch = 16;

size_t get_subgroup_size(gpu_arch arch) {
    switch (arch) {
    case gpu_arch::gen9:
    case gpu_arch::gen11:
    case gpu_arch::xe_lp:
    case gpu_arch::xe_hp:
    case gpu_arch::xe_hpg:
        return 8;
    case gpu_arch::xe2:
    case gpu_arch::xe3:
    default:
        return 16;
    }
}

// Whether the opt stage, which a work group runs on several tokens at a time, supports the head sizes. The V columns have
// to fill at least two subgroups, which share the inputs.
bool supports_opt_stage(const RuntimeParams& params) {
    const auto& k_head_dim = params.get_input_layout(0).get_partial_shape()[3];
    const auto& v_head_dim = params.get_input_layout(2).get_partial_shape()[3];
    return k_head_dim == 128 && v_head_dim.is_static() && v_head_dim.get_length() % (2 * v_block_size) == 0;
}

// The larger work groups of the opt stage start later, which pays off from about one full batch of tokens: decode, also of
// a few tokens at a time, stays on the ref stage.
bool uses_opt_stage(const RuntimeParams& params) {
    return supports_opt_stage(params) && params.get_input_layout(0).get_partial_shape()[1].get_length() >= static_cast<int64_t>(token_batch);
}

// Subgroups per work group of the opt stage.
size_t get_group_subgroups(const RuntimeParams& params) {
    // Fastest on Xe-HPG (32 subgroups of 8), Xe2 and Xe3 (16 of 16).
    const auto& info = params.get_device_info();
    const size_t work_group_size = std::min<size_t>(256, info.max_work_group_size);
    size_t subgroups = work_group_size / get_subgroup_size(info.arch);
    const auto v_blocks = params.get_input_layout(2).get_partial_shape()[3].get_length() / v_block_size;
    while (v_blocks % subgroups != 0) {
        subgroups /= 2;
    }
    return subgroups;
}

class GatedDeltaNetRefGenerator : public KernelGenerator {
public:
    GatedDeltaNetRefGenerator() : GatedDeltaNetRefGenerator("gated_delta_net_ref") {}

protected:
    explicit GatedDeltaNetRefGenerator(std::string_view kernel_name) : KernelGenerator(kernel_name) {}

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<gated_delta_net>();
        const auto& q_shape = params.get_input_layout(0).get_partial_shape();
        const size_t q_head_nums = q_shape[2].get_length();
        const size_t k_head_dims = q_shape[3].get_length();
        const auto& v_shape = params.get_input_layout(2).get_partial_shape();
        const size_t v_head_nums = v_shape[2].get_length();
        const size_t v_head_dims = v_shape[3].get_length();
        const float scale_factor = 1.0F / std::sqrt(static_cast<float>(k_head_dims));
        const auto output_state = params.output_layouts.size() > 1 ? 1 : 0;

        jit.make("K_HEAD_NUM", q_head_nums);
        jit.make("V_HEAD_NUM", v_head_nums);
        jit.make("K_HEAD_DIM", k_head_dims);
        jit.make("V_HEAD_DIM", v_head_dims);
        jit.make("SUBGROUP_SIZE", get_subgroup_size(params.get_device_info().arch));
        jit.make("V_BLOCK_SIZE", v_block_size);
        jit.make("FUSE_QK_L2NORM", desc->fuse_qk_l2norm ? 1 : 0);
        jit.make("Q_L2_NORM_EPS", desc->q_l2_norm_eps);
        jit.make("K_L2_NORM_EPS", desc->k_l2_norm_eps);
        jit.make("SCALE_FACTOR", scale_factor);
        jit.make("OUTPUT_STATE", output_state);

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        for (uint32_t i = 0; i < params.input_layouts.size(); i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }

        for (uint32_t i = 0; i < params.output_layouts.size(); i++) {
            args.push_back({ArgumentDescriptor::Types::OUTPUT, i});
        }
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 1});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 2});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 3});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 4});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 5});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 6});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            const auto& q_shape = params.get_input_layout(0).get_partial_shape();
            const auto& v_shape = params.get_input_layout(2).get_partial_shape();
            const size_t batch = q_shape[0].get_length();
            const size_t seq_len = q_shape[1].get_length();
            const size_t head_nums = v_shape[2].get_length();
            const size_t v_head_dims = v_shape[3].get_length();
            const size_t v_blocks = (v_head_dims + v_block_size - 1) / v_block_size;
            const size_t subgroup_size = get_subgroup_size(params.get_device_info().arch);

            auto get_head_offset = [](const cldnn::layout& layout) {
                const auto& lower_pads = layout.data_padding._lower_size;
                return lower_pads.size() > 2 ? lower_pads[2] : 0;
            };

            const auto& q_pitches = params.input_layouts[0].get_pitches();
            const auto& k_pitches = params.input_layouts[1].get_pitches();
            const auto& v_pitches = params.input_layouts[2].get_pitches();

            size_t query_offset = get_head_offset(params.input_layouts[0]);
            size_t key_offset = get_head_offset(params.input_layouts[1]);
            size_t value_offset = get_head_offset(params.input_layouts[2]);

            const int32_t q_t_stride =
                q_pitches.size() > 1 ? static_cast<int32_t>(q_pitches[1]) : static_cast<int32_t>(q_shape[2].get_length() * q_shape[3].get_length());
            const int32_t k_t_stride =
                k_pitches.size() > 1 ? static_cast<int32_t>(k_pitches[1]) : static_cast<int32_t>(q_shape[2].get_length() * q_shape[3].get_length());
            const int32_t v_t_stride =
                v_pitches.size() > 1 ? static_cast<int32_t>(v_pitches[1]) : static_cast<int32_t>(v_shape[2].get_length() * v_shape[3].get_length());

            wgs.global = {batch, head_nums, v_blocks * subgroup_size};
            wgs.local = {1, 1, subgroup_size};

            kd.params.scalars.clear();
            std::vector<int32_t> scalars{static_cast<int32_t>(seq_len),
                                         static_cast<int32_t>(query_offset),
                                         static_cast<int32_t>(key_offset),
                                         static_cast<int32_t>(value_offset),
                                         q_t_stride,
                                         k_t_stride,
                                         v_t_stride};
            for (auto i : scalars) {
                scalar_desc desc;
                desc.t = scalar_desc::Types::INT32;
                desc.v.s32 = static_cast<int32_t>(i);
                kd.params.scalars.push_back(desc);
            }
        }};
    }
};

class GatedDeltaNetOptGenerator : public GatedDeltaNetRefGenerator {
public:
    GatedDeltaNetOptGenerator() : GatedDeltaNetRefGenerator("gated_delta_net_opt") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GatedDeltaNetRefGenerator::get_jit_constants(params);
        jit.make("GROUP_SUBGROUPS", get_group_subgroups(params));
        jit.make("TOKEN_BATCH", token_batch);
        return jit;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[set_ref_dispatch = GatedDeltaNetRefGenerator::get_dispatch_data_func()](const RuntimeParams& params,
                                                                                                         KernelData& kd,
                                                                                                         ImplRuntimeParams* rt_params) {
            set_ref_dispatch(params, kd, rt_params);
            kd.params.workGroups.local[2] *= get_group_subgroups(params);
        }};
    }
};

class GatedDeltaNetRefImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GatedDeltaNetRefImpl)

    Stage::Ptr gated_delta_net = make_stage<GatedDeltaNetRefGenerator>();
    Stage::Ptr gated_delta_net_opt = make_stage<GatedDeltaNetOptGenerator>();

    GatedDeltaNetRefImpl() : PrimitiveImplOCL(GatedDeltaNetRef::get_type_info_static()) {}
    GatedDeltaNetRefImpl(const program_node& node, const RuntimeParams& params) : GatedDeltaNetRefImpl() {
        add_stage(gated_delta_net, params);
        if (params.is_dynamic() ? supports_opt_stage(params) : uses_opt_stage(params)) {
            add_stage(gated_delta_net_opt, params);
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GatedDeltaNetRefImpl>(this);
    }

    // Indices in the order of make_stage().
    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const RuntimeParams& params) const override {
        return {has_stage(gated_delta_net_opt) && uses_opt_stage(params) ? size_t{1} : size_t{0}};
    }
};

}  // namespace

std::unique_ptr<primitive_impl> GatedDeltaNetRef::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<gated_delta_net>());
    return std::make_unique<GatedDeltaNetRefImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::gated_delta_net)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GatedDeltaNetRefImpl)
