// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gated_delta_net_ref.hpp"

#include <algorithm>
#include <limits>

#include "intel_gpu/primitives/gated_delta_net.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t v_block_size = 4;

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

class GatedDeltaNetRefGenerator : public KernelGenerator {
public:
    GatedDeltaNetRefGenerator() : KernelGenerator("gated_delta_net_ref") {}

protected:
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

class GatedDeltaNetRefImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GatedDeltaNetRefImpl)

    Stage::Ptr gated_delta_net = make_stage<GatedDeltaNetRefGenerator>();

    GatedDeltaNetRefImpl() : PrimitiveImplOCL(GatedDeltaNetRef::get_type_info_static()) {}
    GatedDeltaNetRefImpl(const program_node& node, const RuntimeParams& params) : GatedDeltaNetRefImpl() {
        add_stage(gated_delta_net, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GatedDeltaNetRefImpl>(this);
    }
};

class GatedDeltaNetReplayGenerator : public KernelGenerator {
public:
    GatedDeltaNetReplayGenerator() : KernelGenerator("gated_delta_net_replay", "ref") {}

protected:
    JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto q = params.get_input_layout(0).get_partial_shape();
        const auto k = params.get_input_layout(1).get_partial_shape();
        const auto v = params.get_input_layout(2).get_partial_shape();
        jit.make("Q_HEAD_NUM", q[2].get_length());
        jit.make("K_HEAD_NUM", k[2].get_length());
        jit.make("V_HEAD_NUM", v[2].get_length());
        jit.make("K_HEAD_DIM", k[3].get_length());
        jit.make("V_HEAD_DIM", v[3].get_length());
        jit.make("GATE_DIM", params.get_input_layout(4).get_partial_shape()[3].get_length());
        jit.make("SUBGROUP_SIZE", get_subgroup_size(params.get_device_info().arch));
        jit.make("V_BLOCK_SIZE", v_block_size);
        jit.make("GROUPED_HEADS", params.typed_desc<gated_delta_net>()->grouped_heads ? 1 : 0);
        jit.make("SCALE_FACTOR", 1.0F / std::sqrt(static_cast<float>(k[3].get_length())));
        return jit;
    }

    Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }
        for (uint32_t i = 0; i < params.input_layouts.size(); ++i) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 1});
        for (uint32_t i = 0; i < 3; ++i) {
            args.push_back({ArgumentDescriptor::Types::SCALAR, i});
        }
        return args;
    }

    DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kernel, ImplRuntimeParams*) {
            const auto v = params.get_input_layout(2).get_partial_shape();
            const auto batch = v[0].get_length();
            const auto tokens = v[1].get_length();
            const auto pending = params.get_input_layout(6).get_partial_shape()[1].get_length();
            constexpr auto max_i32 = std::numeric_limits<int32_t>::max();
            OPENVINO_ASSERT(batch <= max_i32 && tokens <= max_i32 - pending, "GatedDeltaNet replay dimensions exceed the kernel's index range");
            const auto heads = static_cast<size_t>(v[2].get_length());
            const auto width = static_cast<size_t>(v[3].get_length());
            const auto local = get_subgroup_size(params.get_device_info().arch);
            const auto blocks = (width + v_block_size - 1) / v_block_size;
            kernel.params.workGroups.global = {std::max(static_cast<size_t>(batch) * heads * blocks, size_t{1}) * local, 1, 1};
            kernel.params.workGroups.local = {local, 1, 1};
            kernel.params.scalars.clear();
            for (const auto size : {batch, tokens, pending}) {
                scalar_desc scalar;
                scalar.t = scalar_desc::Types::INT32;
                scalar.v.s32 = static_cast<int32_t>(size);
                kernel.params.scalars.push_back(scalar);
            }
        }};
    }
};

class GatedDeltaNetReplayImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GatedDeltaNetReplayImpl)

    Stage::Ptr replay = make_stage<GatedDeltaNetReplayGenerator>();

    GatedDeltaNetReplayImpl() : PrimitiveImplOCL(GatedDeltaNetReplayImplManager::get_type_info_static()) {}
    explicit GatedDeltaNetReplayImpl(const RuntimeParams& params) : GatedDeltaNetReplayImpl() {
        add_stage(replay, params);
    }

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GatedDeltaNetReplayImpl>(this);
    }
};

}  // namespace

std::unique_ptr<primitive_impl> GatedDeltaNetRef::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<gated_delta_net>());
    return std::make_unique<GatedDeltaNetRefImpl>(node, params);
}

bool GatedDeltaNetReplayImplManager::validate_impl(const program_node& node) const {
    const auto desc = node.as<gated_delta_net>().get_primitive();
    if (!desc->has_replay() || desc->output_size() != 2) {
        return false;
    }

    for (size_t i = 0; i < desc->input_size(); ++i) {
        const auto& layout = node.get_input_layout(i);
        const auto type = layout.data_type;
        if (layout.format != format::bfyx || (i < 10 && !one_of(type, {ov::element::f16, ov::element::f32})) || (i == 10 && type != ov::element::i32) ||
            (i == 11 && type != ov::element::i32)) {
            return false;
        }
        if (i < 10) {
            const auto& shape = layout.get_partial_shape();
            if (shape.rank() != 4 || shape[2].is_dynamic() || shape[3].is_dynamic() || shape[2].get_length() <= 0 || shape[3].get_length() <= 0) {
                return false;
            }
        }
    }

    const auto shape = [&node](size_t input) -> const ov::PartialShape& {
        return node.get_input_layout(input).get_partial_shape();
    };
    const auto hv = shape(2)[2].get_length();
    const auto& dk = shape(1)[3];
    const auto& dv = shape(2)[3];
    const auto& gate_width = shape(4)[3];
    if (hv % shape(0)[2].get_length() != 0 || hv % shape(1)[2].get_length() != 0 || (gate_width != 1 && gate_width != dk)) {
        return false;
    }
    if (shape(0)[3] != dk || shape(3)[1] != hv || shape(3)[2] != dv || shape(3)[3] != dk ||
        shape(4)[2] != hv || shape(5)[2] != hv || shape(5)[3] != 1 ||
        shape(6)[2] != shape(1)[2] || shape(6)[3] != dk ||
        shape(7)[2] != hv || shape(7)[3] != dv ||
        shape(8)[2] != hv || shape(8)[3] != gate_width || shape(9)[2] != hv || shape(9)[3] != 1) {
        return false;
    }

    const auto valid_output = [&node, &shape](size_t output, size_t type_input, size_t shape_input) {
        const auto& layout = node.get_output_layout(output);
        return layout.format == format::bfyx && layout.data_type == node.get_input_layout(type_input).data_type &&
               layout.get_partial_shape().rank() == 4 && layout.get_partial_shape().compatible(shape(shape_input));
    };
    return valid_output(0, 0, 2) && valid_output(1, 3, 3);
}

std::unique_ptr<primitive_impl> GatedDeltaNetReplayImplManager::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.as<gated_delta_net>().get_primitive()->has_replay());
    return std::make_unique<GatedDeltaNetReplayImpl>(params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::gated_delta_net)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GatedDeltaNetRefImpl)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GatedDeltaNetReplayImpl)
