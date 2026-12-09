// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "group_normalization_fsv16.hpp"

#include <algorithm>
#include <cstdint>

#include "common_utils/jitter.hpp"
#include "common_utils/kernel_generator_base.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/group_normalization.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "ocl_v2/utils/fused_ops_jitter.hpp"
#include "ocl_v2/utils/jitter.hpp"
#include "primitive_inst.h"
#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t fsv = 16;
constexpr size_t simd = fsv;
constexpr size_t max_lws0 = 256;
constexpr size_t kMaxSpatialTiles = 128;

size_t clamp_lws0(size_t desired_lws0, const cldnn::device_info& dev_info) {
    const size_t limit = std::min<size_t>(max_lws0, dev_info.max_work_group_size);
    size_t lws = desired_lws0;
    while (lws > simd && lws > limit) {
        lws >>= 1;
    }
    return std::max<size_t>(simd, (lws / simd) * simd);
}

size_t calc_num_spatial_tiles(size_t b, size_t f, size_t y, size_t x, size_t eu_cnt) {
    const size_t bf_blocks = std::max<size_t>(1, b * ceil_div(std::max<size_t>(1, f), fsv));
    const size_t spatial = y * x;
    const size_t max_tiles_by_work = std::max<size_t>(1, ceil_div(spatial, 512));
    const size_t target_wgs = std::max<size_t>(256, eu_cnt * 4);
    const size_t tiles_for_occ = std::max<size_t>(1, ceil_div(target_wgs, bf_blocks));
    return std::min({kMaxSpatialTiles, max_tiles_by_work, tiles_for_occ});
}

ov::element::Type get_activation_type(const RuntimeParams& params) {
    if (params.get_input_layout(0).data_type == ov::element::f16) {
        return ov::element::f16;
    }
    return ov::element::f32;
}

ov::element::Type get_accumulator_type(const RuntimeParams&) {
    return ov::element::f32;
}

bool allow_fused_kernel(const program_node& node) {
    if (node.is_dynamic()) {
        return false;
    }

    const auto& in0_layout = node.get_input_layout(0);
    const auto& out_layout = node.get_output_layout(0);
    if (!in0_layout.is_static() || !out_layout.is_static()) {
        return false;
    }

    if (in0_layout.format != format::b_fs_yx_fsv16 || out_layout.format != format::b_fs_yx_fsv16) {
        return false;
    }

    if (in0_layout.data_padding != padding() || out_layout.data_padding != padding()) {
        return false;
    }

    auto feature_dim = extract_dim(ChannelName::FEATURE, in0_layout);
    if (feature_dim.is_dynamic() || feature_dim.get_length() <= 0 || feature_dim.get_length() % static_cast<int64_t>(fsv) != 0) {
        return false;
    }

    const int64_t f = feature_dim.get_length();
    const int64_t num_groups = node.as<group_normalization>().get_primitive()->num_groups;
    if (num_groups <= 0 || (f % num_groups) != 0) {
        return false;
    }

    const int64_t group_size = f / num_groups;
    if (group_size <= 0 || (static_cast<int64_t>(fsv) % group_size) != 0) {
        return false;
    }

    const size_t b = extract_channel(ChannelName::BATCH, in0_layout);
    const size_t y = extract_channel(ChannelName::Y, in0_layout);
    const size_t x = extract_channel(ChannelName::X, in0_layout);
    const size_t spatial = y * x;
    if (b == 0 || spatial == 0) {
        return false;
    }

    const size_t bf_blocks = b * (static_cast<size_t>(f) / fsv);
    const size_t eu_cnt = std::max<size_t>(1, node.get_program().get_engine().get_device_info().execution_units_count);
    return spatial <= 4096 && bf_blocks * 8 >= eu_cnt;
}

class GroupNormalizationGeneratorBase : public KernelGenerator {
public:
    explicit GroupNormalizationGeneratorBase(std::string_view name, std::string_view suffix) : KernelGenerator(name, suffix) {}
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<group_normalization>();
        jit.make("EPSILON", static_cast<float>(desc->epsilon));
        jit.make("NUM_GROUPS", desc->num_groups);
        jit.make("SIMD", simd);
        jit.make("FSV", fsv);

        if (params.is_dynamic()) {
            jit.make("GWS0", "get_global_size(0)");
            jit.make("LWS0", "get_local_size(0)");
            jit.make("SLM_SIZE", max_lws0);
        } else {
            KernelData kd;
            get_dispatch_data_func()(params, kd);
            const auto& wgs = kd.params.workGroups;

            jit.make("GWS0", wgs.global[0]);
            jit.make("LWS0", wgs.local[0]);
            jit.make("SLM_SIZE", std::max<size_t>(simd, wgs.local[0]));
        }

        auto activation_type = get_activation_type(params);
        jit.add(make_type_jit_constants("ACTIVATION", activation_type));
        jit.add(make_type_jit_constants("ACCUMULATOR", get_accumulator_type(params)));

        return jit;
    }
};

class GroupNormalizationGeneratorFused : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorFused() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "group_norm_fused") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_FUSED", 1);

        if (params.has_fused_primitives()) {
            FusedOpsConfiguration conf = {"", std::vector<std::string>{"(b)", "(f)", "(y)", "(x)"}, "normalized", get_activation_type(params), 1};
            jit.add(make_fused_ops_jit_constants(params, {conf}));
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INPUT, 1});
        args.push_back({ArgumentDescriptor::Types::INPUT, 2});
        add_fused_ops_arguments(args, params);
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& in_l = params.input_layouts[0];

            const size_t b = extract_channel(ChannelName::BATCH, in_l);
            const size_t f = extract_channel(ChannelName::FEATURE, in_l);
            const size_t y = extract_channel(ChannelName::Y, in_l);
            const size_t x = extract_channel(ChannelName::X, in_l);
            const size_t spatial = x * y;

            size_t desired_lws0 = max_lws0;
            if (spatial < 32) {
                desired_lws0 = 16;
            } else if (spatial < 64) {
                desired_lws0 = 64;
            } else if (spatial < 128) {
                desired_lws0 = 128;
            }
            const size_t lws0 = clamp_lws0(desired_lws0, params.get_device_info());

            wgs.local = {lws0, 1, 1};
            wgs.global = {lws0, std::max<size_t>(1, ceil_div(f, fsv) * b), 1};
        }};
    }
};

class GroupNormalizationGeneratorCalcSQRMean : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorCalcSQRMean() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "calc_sqr_mean") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_FEATURE_MEAN_SQR_MEAN", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& in_l = params.input_layouts[0];

            const size_t b = extract_channel(ChannelName::BATCH, in_l);
            const size_t f = extract_channel(ChannelName::FEATURE, in_l);
            const size_t y = extract_channel(ChannelName::Y, in_l);
            const size_t x = extract_channel(ChannelName::X, in_l);
            const size_t spatial = x * y;

            const auto& dev_info = params.get_device_info();
            const uint32_t num_tiles = static_cast<uint32_t>(calc_num_spatial_tiles(b, f, y, x, dev_info.execution_units_count));
            const size_t pixels_per_tile = ceil_div(std::max<size_t>(1, spatial), static_cast<size_t>(num_tiles));
            const size_t desired_lws0 = (pixels_per_tile >= 128) ? 256 : ((pixels_per_tile >= 32) ? 64 : 16);
            const size_t lws0 = clamp_lws0(desired_lws0, dev_info);

            wgs.local = {lws0, 1, 1};
            wgs.global = {lws0, std::max<size_t>(1, ceil_div(f, fsv) * b), static_cast<size_t>(num_tiles)};

            kd.params.scalars.resize(1);
            kd.params.scalars[0].t = scalar_desc::Types::UINT32;
            kd.params.scalars[0].v.u32 = num_tiles;
        }};
    }
};

class GroupNormalizationGeneratorCalcMeanVariance : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorCalcMeanVariance() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "calc_mean_variance") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_GROUP_MEAN_VARIANCE", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3});
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& in_l = params.input_layouts[0];
            auto desc = params.typed_desc<group_normalization>();
            const size_t num_groups = std::max<size_t>(1, static_cast<size_t>(desc->num_groups));

            const size_t b = extract_channel(ChannelName::BATCH, in_l);
            const size_t f = extract_channel(ChannelName::FEATURE, in_l);
            const size_t y = extract_channel(ChannelName::Y, in_l);
            const size_t x = extract_channel(ChannelName::X, in_l);

            const auto& dev_info = params.get_device_info();
            const uint32_t num_tiles = static_cast<uint32_t>(calc_num_spatial_tiles(b, f, y, x, dev_info.execution_units_count));
            const size_t group_size = std::max<size_t>(1, f / num_groups);
            const size_t total_partials = group_size * static_cast<size_t>(num_tiles);
            const size_t desired_lws0 = (total_partials >= 128) ? 256 : ((total_partials >= 32) ? 64 : 16);
            const size_t lws0 = clamp_lws0(desired_lws0, dev_info);

            wgs.local = {lws0, 1, 1};
            wgs.global = {lws0, std::max<size_t>(1, b * num_groups), 1};

            kd.params.scalars.resize(1);
            kd.params.scalars[0].t = scalar_desc::Types::UINT32;
            kd.params.scalars[0].v.u32 = num_tiles;
        }};
    }
};

class GroupNormalizationGeneratorFinalKernel : public GroupNormalizationGeneratorBase {
public:
    GroupNormalizationGeneratorFinalKernel() : GroupNormalizationGeneratorBase("group_normalization_fsv16", "final") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GroupNormalizationGeneratorBase::get_jit_constants(params);
        jit.make("GROUP_NORM_KERNEL_FINAL", 1);

        if (params.has_fused_primitives()) {
            FusedOpsConfiguration conf = {"", std::vector<std::string>{"(b)", "(f)", "(y)", "(x)"}, "normalized", get_activation_type(params), 1};
            jit.add(make_fused_ops_jit_constants(params, {conf}));
        }

        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;

        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INPUT, 1});
        args.push_back({ArgumentDescriptor::Types::INPUT, 2});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        add_fused_ops_arguments(args, params);
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 2});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 3});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& ol = params.output_layouts[0];

            const size_t x = extract_channel(ChannelName::X, ol);
            const size_t y = extract_channel(ChannelName::Y, ol);
            const size_t f = extract_channel(ChannelName::FEATURE, ol);
            const size_t b = extract_channel(ChannelName::BATCH, ol);

            const size_t num_chunks = std::max<size_t>(1, ceil_div(x * y, 8));
            const size_t desired_lws0 = (num_chunks >= 16) ? 256 : ((num_chunks >= 4) ? 64 : 16);
            const size_t lws0 = clamp_lws0(desired_lws0, params.get_device_info());

            wgs.local = {lws0, 1, 1};
            wgs.global = {align_to(num_chunks * fsv, lws0), std::max<size_t>(1, ceil_div(f, fsv) * b), 1};
        }};
    }
};

class GroupNormalizationFsv16OptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GroupNormalizationFsv16OptImpl)

    Stage::Ptr fused_calc = make_stage<GroupNormalizationGeneratorFused>();
    Stage::Ptr calc_sqr_mean = make_stage<GroupNormalizationGeneratorCalcSQRMean>();
    Stage::Ptr calc_mean_variance = make_stage<GroupNormalizationGeneratorCalcMeanVariance>();
    Stage::Ptr final_normalize = make_stage<GroupNormalizationGeneratorFinalKernel>();

    GroupNormalizationFsv16OptImpl() : PrimitiveImplOCL(GroupNormalizationFsv16Opt::get_type_info_static()) {}
    GroupNormalizationFsv16OptImpl(const program_node& node, const RuntimeParams& params) : GroupNormalizationFsv16OptImpl() {
        if (allow_fused_kernel(node)) {
            add_stage(fused_calc, params);
        } else {
            add_stage(calc_sqr_mean, params);
            add_stage(calc_mean_variance, params);
            add_stage(final_normalize, params);
        }
    }

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GroupNormalizationFsv16OptImpl>(this);
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (has_stage(fused_calc)) {
            return {};
        }

        // Use get_max_shape() for upper bounded dynamic shape. This is not called for non upper bounded dynamic shape.
        const auto& out_l = params.output_layouts[0];
        const auto& shape = out_l.get_partial_shape().get_max_shape();
        const size_t B = std::max<size_t>(1, shape.size() > 0 ? shape[0] : 1);
        const size_t F = std::max<size_t>(1, shape.size() > 1 ? shape[1] : 1);
        const size_t Y = std::max<size_t>(1, shape.size() > 2 ? shape[2] : 1);
        const size_t X = std::max<size_t>(1, shape.size() > 3 ? shape[3] : 1);

        const size_t bf_aligned = B * align_to(F, fsv);
        const size_t eu_cnt = params.get_device_info().execution_units_count;
        const size_t max_tiles = calc_num_spatial_tiles(B, F, Y, X, eu_cnt);
        size_t partial_elems = bf_aligned * max_tiles;
        if (out_l.is_dynamic()) {
            const size_t target_wgs = std::max<size_t>(256, eu_cnt * 4);
            const size_t max_bf_blocks = std::max<size_t>(1, B * ceil_div(F, fsv));
            const size_t max_tiles_upper = std::min<size_t>(kMaxSpatialTiles, std::max<size_t>(1, ceil_div(Y * X, 512)));
            partial_elems = std::max(partial_elems, std::min(bf_aligned * max_tiles_upper, (target_wgs + max_bf_blocks) * fsv));
        }

        auto partial_buf = BufferDescriptor{partial_elems, ov::element::f32};
        auto stat_buf = BufferDescriptor{bf_aligned, ov::element::f32};
        return {partial_buf, partial_buf, stat_buf, stat_buf};
    }
};

}  // namespace

std::unique_ptr<primitive_impl> GroupNormalizationFsv16Opt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<group_normalization>());
    return std::make_unique<GroupNormalizationFsv16OptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GroupNormalizationFsv16OptImpl)
