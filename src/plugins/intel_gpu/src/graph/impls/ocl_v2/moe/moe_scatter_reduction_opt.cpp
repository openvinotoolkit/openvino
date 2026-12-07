// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "moe_scatter_reduction_opt.hpp"

#include <algorithm>

#include "../common_utils/dispatch_utils.hpp"
#include "../common_utils/jitter.hpp"
#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "intel_gpu/primitives/moe_scatter_reduction.hpp"

namespace ov::intel_gpu::ocl {
namespace {

using namespace ov::intel_gpu::ocl;
class MoeScatterReductionOptGenerator : public KernelGenerator {
public:
    MoeScatterReductionOptGenerator() : KernelGenerator("moe_scatter_reduction_opt") {}

protected:
    static size_t get_hidden_size(const RuntimeParams& params) {
        const auto& pshape = params.input_layouts[0].get_partial_shape();
        return static_cast<size_t>(pshape[pshape.size() - 1].get_length());
    }

    static size_t get_vec_block_size(const RuntimeParams& params, size_t hidden_size) {
        if (params.input_layouts[0].data_type == ov::element::f16 && hidden_size % 8 == 0) {
            return 8;
        }
        return MoeScatterReductionOpt::block_size;
    }

    static auto calc_thread_count(const RuntimeParams& params, const size_t vector_size, const size_t hidden_size) {
        const auto& info = params.get_device_info();
        const size_t max_wgs = info.max_work_group_size;
        const size_t sg_size = (info.arch >= gpu_arch::xe2) ? 32 : 16;
        const size_t vec_count = std::max<size_t>(1, (hidden_size + vector_size - 1) / vector_size);
        const size_t max_allowed = std::min<size_t>(256, (max_wgs >= sg_size) ? (max_wgs / sg_size) * sg_size : max_wgs);

        size_t local_threads = 1;
        if (max_allowed == 0) {
            local_threads = std::min<size_t>(max_wgs, vec_count);
        } else if (vec_count <= 128) {
            const size_t aligned = ((vec_count + sg_size - 1) / sg_size) * sg_size;
            local_threads = std::min<size_t>(aligned, max_allowed);
        } else if (max_allowed >= 256 && (vec_count % 256 == 0 || (vec_count > 512 && vec_count % 128 != 0))) {
            local_threads = 256;
        } else {
            local_threads = std::min<size_t>(128, max_allowed);
        }

        const size_t batches_per_thread = (vec_count + local_threads - 1) / local_threads;
        return std::tuple{local_threads, batches_per_thread};
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        const size_t hidden_size = get_hidden_size(params);
        const size_t vec_blk_size = get_vec_block_size(params, hidden_size);
        auto [local_threads_count, batches_per_thread] = calc_thread_count(params, vec_blk_size, hidden_size);
        (void)local_threads_count;

        const auto& desc = params.typed_desc<moe_scatter_reduction>();

        jit.make("ACTIVE_EXPERTS", desc->num_active_experts_per_token);
        jit.make("HIDDEN_SIZE", hidden_size);
        jit.make("VEC_BLK_SIZE", vec_blk_size);
        jit.make("BATCHES_PER_THREAD", batches_per_thread);
        jit.make("ONEDNN_GROUPED_GEMM_USED", desc->onednn_grouped_gemm_used);

        return jit;
    }

    Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        uint32_t num_of_inputs = 7;

        for (uint32_t i = 0; i < num_of_inputs; i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* /*rt_params*/) {
            auto& wgs = kd.params.workGroups;

            if (!params.is_dynamic()) {
                const size_t hidden_size = get_hidden_size(params);
                const size_t vec_blk_size = get_vec_block_size(params, hidden_size);
                auto [local_threads_count, batches_per_thread] = calc_thread_count(params, vec_blk_size, hidden_size);
                (void)batches_per_thread;

                auto num_tokens = extract_channel(ChannelName::BATCH, params.input_layouts[1]);

                wgs.global = {num_tokens * local_threads_count, 1, 1};
                wgs.local = {local_threads_count, 1, 1};
            }
        }};
    }
};

class MoeScatterReductionOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::MoeScatterReductionOptImpl)

    Stage::Ptr moe_scatter_reduction = make_stage<MoeScatterReductionOptGenerator>();

    MoeScatterReductionOptImpl() : PrimitiveImplOCL(MoeScatterReductionOpt::get_type_info_static()) {}
    MoeScatterReductionOptImpl(const program_node& node, const RuntimeParams& params) : MoeScatterReductionOptImpl() {
        add_stage(moe_scatter_reduction, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<MoeScatterReductionOptImpl>(this);
    }
};

}  // namespace

std::unique_ptr<primitive_impl> MoeScatterReductionOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<moe_scatter_reduction>());
    return std::make_unique<MoeScatterReductionOptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::MoeScatterReductionOptImpl)
