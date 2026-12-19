// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "group_normalization_fsv16.hpp"

#include <algorithm>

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
constexpr size_t max_sub_groups = 16;
constexpr size_t max_wg_size = fsv * max_sub_groups;
constexpr size_t max_spatial_splits = 32;
constexpr size_t min_spatial_for_split = 8192;
constexpr size_t min_pixels_per_split = 2048;
constexpr size_t final_blocks_per_sg = 4;

size_t get_spatial_splits(const RuntimeParams& params) {
    if (params.is_dynamic()) {
        return 1;
    }

    const auto& in_l = params.input_layouts[0];
    const size_t x = extract_channel(ChannelName::X, in_l);
    const size_t y = extract_channel(ChannelName::Y, in_l);
    const size_t f = extract_channel(ChannelName::FEATURE, in_l);
    const size_t b = extract_channel(ChannelName::BATCH, in_l);
    const size_t spatial = x * y;
    const size_t num_bf16 = ceil_div(f, fsv) * b;

    if (spatial < min_spatial_for_split || num_bf16 == 0) {
        return 1;
    }

    const size_t eu_count = params.get_device_info().execution_units_count;
    const size_t target_wgs = std::max<size_t>(eu_count, 64);
    if (num_bf16 >= target_wgs) {
        return 1;
    }

    size_t splits = ceil_div(target_wgs, num_bf16);
    const size_t max_by_spatial = std::max<size_t>(1, spatial / min_pixels_per_split);
    splits = std::min({splits, max_by_spatial, max_spatial_splits});
    return std::max<size_t>(1, splits);
}

bool allow_fused_kernel(const program_node& node) {
    const auto& in0_layout = node.get_input_layout(0);
    const auto& out_layout = node.get_output_layout(0);

    if (out_layout.format != format::b_fs_yx_fsv16) {
        return false;
    }

    if (in0_layout.data_padding != padding() || in0_layout.data_padding.is_dynamic() ||
        out_layout.data_padding != padding() || out_layout.data_padding.is_dynamic()) {
        return false;
    }

    auto feature_dim = extract_dim(ChannelName::FEATURE, in0_layout);
    if (feature_dim.is_dynamic() || feature_dim.get_length() <= 0 || feature_dim.get_length() % fsv != 0) {
        return false;
    }

    int64_t num_groups = node.as<group_normalization>().get_primitive()->num_groups;
    if (num_groups <= 0 || feature_dim.get_length() % num_groups != 0) {
        return false;
    }
    int64_t group_size = feature_dim.get_length() / num_groups;
    return group_size > 0 && fsv % group_size == 0;
}

class GroupNormalizationGeneratorBase : public KernelGenerator {
public:
    explicit GroupNormalizationGeneratorBase(std::string_view name, std::string_view suffix) : KernelGenerator(name, suffix) {}
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<group_normalization>();
        jit.make("EPSILON", static_cast<float>(desc->epsilon));
        jit.make("NUM_GROUPS", desc->num_groups);
        jit.make("SIMD", fsv);
        jit.make("FSV", fsv);
        jit.make("MAX_SUB_GROUPS", max_sub_groups);
        jit.make("FINAL_BLOCKS_PER_SG", final_blocks_per_sg);

        jit.add(make_type_jit_constants("ACTIVATION", ov::element::f32));
        jit.add(make_type_jit_constants("ACCUMULATOR", ov::element::f32));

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
            FusedOpsConfiguration conf = {"", std::vector<std::string>{"(b)", "(f)", "(y)", "(x)"}, "normalized", ov::element::f32, 1};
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
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            const auto& in_l = params.input_layouts[0];
            const size_t x = extract_channel(ChannelName::X, in_l);
            const size_t y = extract_channel(ChannelName::Y, in_l);
            const size_t f = extract_channel(ChannelName::FEATURE, in_l);
            const size_t b = extract_channel(ChannelName::BATCH, in_l);
            const size_t spatial = x * y;
            const size_t num_bf16 = ceil_div(f, fsv) * b;

            const size_t max_wgs = params.get_device_info().max_work_group_size;
            const size_t max_sg = std::min(max_sub_groups, std::max<size_t>(1, max_wgs / fsv));
            const size_t num_vec8 = std::max<size_t>(1, ceil_div(spatial, 8));
            const size_t num_sg = std::min(max_sg, num_vec8);

            wgs.local = {num_sg * fsv, 1, 1};
            wgs.global = {num_sg * fsv, std::max<size_t>(num_bf16, 1), 1};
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

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;

            const auto& in_l = params.input_layouts[0];
            const size_t x = extract_channel(ChannelName::X, in_l);
            const size_t y = extract_channel(ChannelName::Y, in_l);
            const size_t f = extract_channel(ChannelName::FEATURE, in_l);
            const size_t b = extract_channel(ChannelName::BATCH, in_l);
            const size_t spatial = x * y;
            const size_t num_bf16 = ceil_div(f, fsv) * b;
            const size_t num_splits = get_spatial_splits(params);

            const size_t max_wgs = params.get_device_info().max_work_group_size;
            const size_t max_sg = std::min(max_sub_groups, std::max<size_t>(1, max_wgs / fsv));
            const size_t tile_pixels = ceil_div(spatial, num_splits);
            const size_t num_vec8 = std::max<size_t>(1, ceil_div(tile_pixels, 8));
            const size_t num_sg = std::min(max_sg, num_vec8);

            wgs.local = {num_sg * fsv, 1, 1};
            wgs.global = {num_sg * fsv, std::max<size_t>(num_bf16, 1), num_splits};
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
        args.push_back({ArgumentDescriptor::Types::SCALAR, 0});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& ol = params.output_layouts[0];
            auto desc = params.typed_desc<group_normalization>();
            const size_t num_groups = static_cast<size_t>(desc->num_groups);
            const size_t f = extract_channel(ChannelName::FEATURE, ol);
            const size_t b = extract_channel(ChannelName::BATCH, ol);
            const size_t num_splits = get_spatial_splits(params);

            const size_t group_size = (num_groups > 0) ? (f / num_groups) : 1;
            const size_t max_wgs = params.get_device_info().max_work_group_size;
            const size_t max_lws = std::min(max_wg_size, std::max<size_t>(fsv, (max_wgs / fsv) * fsv));
            const size_t total_items = std::max<size_t>(1, num_splits * group_size);
            const size_t lws0 = std::min(max_lws, align_to(total_items, fsv));

            wgs.local = {lws0, 1, 1};
            wgs.global = {lws0 * std::max<size_t>(num_groups, 1), std::max<size_t>(b, 1), 1};

            kd.params.scalars.clear();
            ScalarDescriptor num_splits_scalar;
            num_splits_scalar.t = ScalarDescriptor::Types::UINT32;
            num_splits_scalar.v.u32 = static_cast<uint32_t>(num_splits);
            kd.params.scalars.push_back(num_splits_scalar);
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
            FusedOpsConfiguration conf = {"", std::vector<std::string>{"(b)", "(f)", "(y)", "(x)"}, "normalized", ov::element::f32, 1};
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
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            assert(!params.is_dynamic());
            auto& wgs = kd.params.workGroups;
            const auto& ol = params.output_layouts[0];

            const size_t x = extract_channel(ChannelName::X, ol);
            const size_t y = extract_channel(ChannelName::Y, ol);
            const size_t f = extract_channel(ChannelName::FEATURE, ol);
            const size_t b = extract_channel(ChannelName::BATCH, ol);
            const size_t spatial = x * y;
            const size_t num_bf16 = ceil_div(f, fsv) * b;

            const size_t pixels_per_sg = final_blocks_per_sg * 8;
            const size_t total_sg_x = std::max<size_t>(1, ceil_div(spatial, pixels_per_sg));
            const size_t max_wgs = params.get_device_info().max_work_group_size;
            const size_t max_sg = std::min(max_sub_groups, std::max<size_t>(1, max_wgs / fsv));
            const size_t num_sg = std::min(max_sg, total_sg_x);
            const size_t num_wg_x = ceil_div(total_sg_x, num_sg);

            wgs.local = {num_sg * fsv, 1, 1};
            wgs.global = {num_wg_x * num_sg * fsv, std::max<size_t>(num_bf16, 1), 1};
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
        const bool can_use_fused = allow_fused_kernel(node);
        if (params.is_dynamic()) {
            if (can_use_fused) {
                add_stage(fused_calc, params);
            }
            add_stage(calc_sqr_mean, params);
            add_stage(calc_mean_variance, params);
            add_stage(final_normalize, params);
        } else if (can_use_fused && get_spatial_splits(params) == 1) {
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

    void update_rt_params(const cldnn::primitive_inst& instance) override {
        update_stages_flags(instance);
        const auto current_flags = instance.get_impl_params()->flags.to_ulong();
        if ((current_flags & (1 << cldnn::ExecutionFlags::SHAPE_CHANGED)) != 0) {
            for (auto& stage : _stages) {
                stage->kd.need_args_update = true;
            }
        }
    }

    std::vector<size_t> get_stages_execution_order(const cldnn::kernel_impl_params& impl_params) const override {
        if (has_stage(fused_calc) && has_stage(calc_sqr_mean)) {
            if (!impl_params.is_dynamic() && get_spatial_splits(impl_params) == 1) {
                return {0};
            }
            return {1, 2, 3};
        }
        return _order;
    }

    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (!has_stage(calc_sqr_mean)) {
            return {};
        }
        // Use get_max_shape() for upper bounded dynamic shape. This is not called for non upper bounded dynamic shape.
        const auto& shape = params.output_layouts[0].get_partial_shape().get_max_shape();
        const size_t batch = std::max<size_t>(shape[0], 1);
        const size_t aligned_f = align_to(shape[1], fsv);
        const size_t splits = params.is_dynamic() ? max_spatial_splits : get_spatial_splits(params);
        auto buf = BufferDescriptor{splits * batch * aligned_f, ov::element::f32};
        return {buf, buf};
    }
};

}  // namespace

std::unique_ptr<primitive_impl> GroupNormalizationFsv16Opt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<group_normalization>());
    return std::make_unique<GroupNormalizationFsv16OptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GroupNormalizationFsv16OptImpl)
