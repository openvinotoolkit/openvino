// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "moe_mask_gen.hpp"

#include <algorithm>
#include <array>

#include "../common_utils/dispatch_utils.hpp"
#include "../common_utils/jitter.hpp"
#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "intel_gpu/primitives/moe_mask_gen.hpp"
#include "intel_gpu/runtime/utils.hpp"

namespace ov::intel_gpu::ocl {
namespace {

// Decode and small micro-batches (<= 32 tokens) run in a single workgroup to avoid
// multi-kernel launch latency; larger prefill batches partition tokens across up to 256 WGs.
constexpr size_t kSmallTokenThreshold = 32;
constexpr size_t kMaxTileWgs = 256;
constexpr size_t kMinTokensPerWg = 4;

enum class MoeMaskGenStage : size_t {
    SINGLE_WG = 0,
    MULTI_WG_HIST = 1,
    MULTI_WG_SCAN = 2,
    MULTI_WG_SCATTER = 3,
};

size_t get_num_tokens(const RuntimeParams& params) {
    OPENVINO_ASSERT(!params.is_dynamic(), "[GPU] moe_mask_gen: runtime shape must be static at dispatch");
    return params.get_input_layout(0).get_shape()[0];
}

size_t calc_num_tile_wgs(size_t num_tokens) {
    const size_t clamped_tokens = std::max<size_t>(num_tokens, 1);
    return std::min<size_t>(kMaxTileWgs, ceil_div(clamped_tokens, kMinTokensPerWg));
}

size_t get_single_or_scan_lws(const RuntimeParams& params) {
    const auto& info = params.get_device_info();
    const size_t sg_size = (info.arch >= gpu_arch::xe2) ? 32 : 16;
    const auto num_total_experts = static_cast<size_t>(params.typed_desc<moe_mask_gen>()->num_total_experts);
    const size_t aligned_experts = align_to(num_total_experts, sg_size);
    const size_t max_lws = std::min<size_t>(256, info.max_work_group_size);
    return std::min<size_t>(aligned_experts, max_lws);
}

size_t get_hist_lws(const RuntimeParams& params) {
    return std::min<size_t>(256, params.get_device_info().max_work_group_size);
}

size_t get_scatter_lws(const RuntimeParams& params) {
    const auto& info = params.get_device_info();
    const auto num_experts = static_cast<size_t>(params.typed_desc<moe_mask_gen>()->num_total_experts);
    static constexpr std::array<size_t, 5> candidates = {256, 128, 64, 32, 16};
    for (const size_t cand : candidates) {
        const size_t slm_bytes = (cand + (1 + cand / 16) * num_experts) * sizeof(int32_t);
        if (cand <= info.max_work_group_size && slm_bytes <= info.max_local_mem_size) {
            return cand;
        }
    }
    OPENVINO_THROW("[GPU] moe_mask_gen: unable to find valid scatter LWS for num_total_experts=", num_experts);
}

class MoeMaskGenGeneratorBase : public KernelGenerator {
public:
    explicit MoeMaskGenGeneratorBase(std::string_view suffix) : KernelGenerator("moe_mask_gen", suffix) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const auto prim = params.typed_desc<moe_mask_gen>();
        jit.make("NUM_TOTAL_EXPERTS", prim->num_total_experts);
        jit.make("NUM_EXPERTS_PER_TOKEN", prim->num_experts_per_token);
        jit.make("ONEDNN_GROUPED_GEMM_USED", prim->onednn_grouped_gemm_used);
        jit.make("MOE_MASK_GEN_MAX_WGS", kMaxTileWgs);
        jit.make("MOE_MASK_GEN_MIN_TOKENS_PER_WG", kMinTokensPerWg);
        return jit;
    }
};

class MoeMaskGenSingleGenerator : public MoeMaskGenGeneratorBase {
public:
    MoeMaskGenSingleGenerator() : MoeMaskGenGeneratorBase("single") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = MoeMaskGenGeneratorBase::get_jit_constants(params);
        jit.make("MOE_MASK_GEN_STAGE_SINGLE", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }
        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        constexpr uint32_t num_of_outputs = 5;
        for (uint32_t i = 0; i < num_of_outputs; i++) {
            args.push_back({ArgumentDescriptor::Types::OUTPUT, i});
        }
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* /*rt_params*/) {
            if (!params.is_dynamic()) {
                auto& wgs = kd.params.workGroups;
                const size_t lws = get_single_or_scan_lws(params);
                wgs.global = {lws, 1, 1};
                wgs.local = {lws, 1, 1};
            }
        }};
    }
};

class MoeMaskGenHistGenerator : public MoeMaskGenGeneratorBase {
public:
    MoeMaskGenHistGenerator() : MoeMaskGenGeneratorBase("hist") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = MoeMaskGenGeneratorBase::get_jit_constants(params);
        jit.make("MOE_MASK_GEN_STAGE_HIST", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }
        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* /*rt_params*/) {
            if (!params.is_dynamic()) {
                auto& wgs = kd.params.workGroups;
                const size_t num_tile_wgs = calc_num_tile_wgs(get_num_tokens(params));
                const size_t lws = get_hist_lws(params);
                wgs.global = {num_tile_wgs * lws, 1, 1};
                wgs.local = {lws, 1, 1};
            }
        }};
    }
};

class MoeMaskGenScanGenerator : public MoeMaskGenGeneratorBase {
public:
    MoeMaskGenScanGenerator() : MoeMaskGenGeneratorBase("scan") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = MoeMaskGenGeneratorBase::get_jit_constants(params);
        jit.make("MOE_MASK_GEN_STAGE_SCAN", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, moe_mask_gen::MoEMaskGenOutputIdx::EXPERTS_INFO_START_IDX});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, moe_mask_gen::MoEMaskGenOutputIdx::EXPERTS_ID});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, moe_mask_gen::MoEMaskGenOutputIdx::TOKENS_LENS_PER_EXPERT});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, moe_mask_gen::MoEMaskGenOutputIdx::NUM_ACTUALLY_USED_EXPERTS});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* /*rt_params*/) {
            if (!params.is_dynamic()) {
                auto& wgs = kd.params.workGroups;
                const size_t lws = get_single_or_scan_lws(params);
                wgs.global = {lws, 1, 1};
                wgs.local = {lws, 1, 1};
            }
        }};
    }
};

class MoeMaskGenScatterGenerator : public MoeMaskGenGeneratorBase {
public:
    MoeMaskGenScatterGenerator() : MoeMaskGenGeneratorBase("scatter") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = MoeMaskGenGeneratorBase::get_jit_constants(params);
        const size_t scatter_lws = get_scatter_lws(params);
        jit.make("MOE_MASK_GEN_STAGE_SCATTER", 1);
        jit.make("MOE_MASK_GEN_SCATTER_LWS", scatter_lws);
        jit.make("MOE_MASK_GEN_SCATTER_BLOCKS", scatter_lws / 16);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }
        args.push_back({ArgumentDescriptor::Types::INPUT, 0});
        args.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        args.push_back({ArgumentDescriptor::Types::OUTPUT, moe_mask_gen::MoEMaskGenOutputIdx::TOKENS_PER_EXPERT});
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* /*rt_params*/) {
            if (!params.is_dynamic()) {
                auto& wgs = kd.params.workGroups;
                const size_t num_tile_wgs = calc_num_tile_wgs(get_num_tokens(params));
                const size_t lws = get_scatter_lws(params);
                wgs.global = {num_tile_wgs * lws, 1, 1};
                wgs.local = {lws, 1, 1};
            }
        }};
    }
};

class MoeMaskGenRefImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::MoeMaskGenRefImpl)

    Stage::Ptr single_wg = make_stage<MoeMaskGenSingleGenerator>();
    Stage::Ptr multi_wg_hist = make_stage<MoeMaskGenHistGenerator>();
    Stage::Ptr multi_wg_scan = make_stage<MoeMaskGenScanGenerator>();
    Stage::Ptr multi_wg_scatter = make_stage<MoeMaskGenScatterGenerator>();

    MoeMaskGenRefImpl() : PrimitiveImplOCL(MoeMaskGenRef::get_type_info_static()) {}
    MoeMaskGenRefImpl(const program_node& /*node*/, const RuntimeParams& params) : MoeMaskGenRefImpl() {
        if (params.is_dynamic()) {
            add_stage(single_wg, params);
            add_stage(multi_wg_hist, params);
            add_stage(multi_wg_scan, params);
            add_stage(multi_wg_scatter, params);
            OPENVINO_ASSERT(_order.size() == 4, "[GPU] moe_mask_gen: failed to initialize all dynamic stages");
        } else if (get_num_tokens(params) <= kSmallTokenThreshold) {
            add_stage(single_wg, params);
            OPENVINO_ASSERT(_order.size() == 1, "[GPU] moe_mask_gen: failed to initialize single-WG stage");
        } else {
            add_stage(multi_wg_hist, params);
            add_stage(multi_wg_scan, params);
            add_stage(multi_wg_scatter, params);
            OPENVINO_ASSERT(_order.size() == 3, "[GPU] moe_mask_gen: failed to initialize multi-WG stages");
        }
    }

    void load(cldnn::BinaryInputBuffer& ib) override {
        PrimitiveImplOCL::load(ib);
        for (auto& stage : _stages) {
            stage->kd.need_args_update = true;
            stage->kd.need_dispatch_data_update = true;
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        auto copy = make_deep_copy<MoeMaskGenRefImpl>(this);
        for (auto& stage : copy->_stages) {
            stage->kd.need_args_update = true;
            stage->kd.need_dispatch_data_update = true;
        }
        return copy;
    }

    void update_rt_params(const cldnn::primitive_inst& instance) override {
        // Accumulate dirty flags across iterations so stages skipped on a decode or prefill step
        // still refresh arguments and workgroup sizes when next selected.
        const auto current_flags = instance.get_impl_params()->flags.to_ulong();
        constexpr size_t mask_args = (1ULL << cldnn::ExecutionFlags::ARG_UPDATE_REQUIRED) | (1ULL << cldnn::ExecutionFlags::IMPL_CHANGED);
        constexpr size_t mask_dispatch = (1ULL << cldnn::ExecutionFlags::SHAPE_CHANGED) | (1ULL << cldnn::ExecutionFlags::IMPL_CHANGED);
        const bool need_args = (current_flags & mask_args) != 0;
        const bool need_dispatch = (current_flags & mask_dispatch) != 0;
        for (auto& stage : _stages) {
            stage->kd.need_args_update |= need_args;
            stage->kd.need_dispatch_data_update |= need_dispatch;
        }
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (!has_stage(multi_wg_hist)) {
            return {};
        }
        const auto num_total_experts = static_cast<size_t>(params.typed_desc<moe_mask_gen>()->num_total_experts);
        return {BufferDescriptor{kMaxTileWgs * num_total_experts, ov::element::i32}};
    }

    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const cldnn::kernel_impl_params& impl_params) const override {
        if (!is_dynamic() || impl_params.is_dynamic()) {
            return _order;
        }
        if (get_num_tokens(impl_params) <= kSmallTokenThreshold) {
            return {static_cast<size_t>(MoeMaskGenStage::SINGLE_WG)};
        }
        return {static_cast<size_t>(MoeMaskGenStage::MULTI_WG_HIST),
                static_cast<size_t>(MoeMaskGenStage::MULTI_WG_SCAN),
                static_cast<size_t>(MoeMaskGenStage::MULTI_WG_SCATTER)};
    }
};

}  // namespace

std::unique_ptr<primitive_impl> MoeMaskGenRef::create_impl(const program_node& node, const RuntimeParams& params) const {
    OPENVINO_ASSERT(node.is_type<moe_mask_gen>());
    return std::make_unique<MoeMaskGenRefImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::moe_mask_gen)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::MoeMaskGenRefImpl)
