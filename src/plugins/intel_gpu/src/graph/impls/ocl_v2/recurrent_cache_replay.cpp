// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "recurrent_cache_replay.hpp"

#include <cmath>

#include "primitive_ocl_base.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {
size_t subgroup_size(gpu_arch arch) {
    return one_of(arch, {gpu_arch::gen9, gpu_arch::gen11, gpu_arch::xe_lp, gpu_arch::xe_hp, gpu_arch::xe_hpg}) ? 8 : 16;
}

class ReplayGenerator : public KernelGenerator {
public:
    explicit ReplayGenerator(bool conv)
        : KernelGenerator(conv ? "recurrent_conv_cache_replay" : "recurrent_gdn_cache_replay", "ref"),
          m_conv(conv) {}

protected:
    JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto constants = KernelGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<recurrent_cache_replay>();
        if (m_conv) {
            constants.make("HISTORY", desc->history);
        } else {
            const auto q = params.get_input_layout(0).get_partial_shape();
            const auto k = params.get_input_layout(1).get_partial_shape();
            const auto v = params.get_input_layout(2).get_partial_shape();
            constants.make("Q_HEAD_NUM", q[2].get_length());
            constants.make("K_HEAD_NUM", k[2].get_length());
            constants.make("V_HEAD_NUM", v[2].get_length());
            constants.make("K_HEAD_DIM", q[3].get_length());
            constants.make("V_HEAD_DIM", v[3].get_length());
            constants.make("GATE_DIM", params.get_input_layout(4).get_partial_shape()[3].get_length());
            constants.make("SUBGROUP_SIZE", subgroup_size(params.get_device_info().arch));
            constants.make("V_BLOCK_SIZE", 4);
            constants.make("GROUPED_HEADS", desc->grouped_heads ? 1 : 0);
            constants.make("SCALE_FACTOR", 1.0F / std::sqrt(float(q[3].get_length())));
        }
        return constants;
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
        return DispatchDataFunc{[conv = m_conv](const RuntimeParams& params, KernelData& kernel, ImplRuntimeParams*) {
            const auto desc = params.typed_desc<recurrent_cache_replay>();
            const auto shape = params.get_input_layout(conv ? 0 : 2).get_partial_shape();
            const auto batch = static_cast<size_t>(shape[conv ? 1 : 0].get_length());
            const auto tokens = static_cast<size_t>(shape[conv ? 2 : 1].get_length());
            const auto width = static_cast<size_t>(shape[3].get_length());
            const auto pending_shape = params.get_input_layout(conv ? 2 : 6).get_partial_shape();
            auto pending = static_cast<size_t>(pending_shape[conv ? 2 : 1].get_length());
            const size_t local = conv ? 256 : subgroup_size(params.get_device_info().arch);
            size_t groups;
            if (conv) {
                const auto history = static_cast<size_t>(desc->history);
                pending -= history;
                groups = (batch * tokens * width + local - 1) / local + (batch * history * width + local - 1) / local;
            } else {
                groups = batch * static_cast<size_t>(shape[2].get_length()) * ((width + 3) / 4);
            }
            kernel.params.workGroups.global = {std::max<size_t>(groups, 1) * local, 1, 1};
            kernel.params.workGroups.local = {local, 1, 1};
            kernel.params.scalars.clear();
            for (const auto value : {batch, tokens, pending}) {
                scalar_desc scalar;
                scalar.t = scalar_desc::Types::INT32;
                scalar.v.s32 = static_cast<int32_t>(value);
                kernel.params.scalars.push_back(scalar);
            }
        }};
    }

private:
    bool m_conv;
};

class CacheReplayImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::CacheReplayImpl)
    Stage::Ptr conv = make_stage<ReplayGenerator>(true);
    Stage::Ptr gdn = make_stage<ReplayGenerator>(false);

    CacheReplayImpl() : PrimitiveImplOCL(RecurrentCacheReplay::get_type_info_static()) {}
    explicit CacheReplayImpl(const RuntimeParams& params) : CacheReplayImpl() {
        const auto desc = params.typed_desc<recurrent_cache_replay>();
        add_stage(desc->history > 0 ? conv : gdn, params);
    }

    std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<CacheReplayImpl>(this);
    }
};
}  // namespace

std::unique_ptr<primitive_impl> RecurrentCacheReplay::create_impl(const program_node& /*node*/, const RuntimeParams& params) const {
    return std::make_unique<CacheReplayImpl>(params);
}
}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::recurrent_cache_replay)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::CacheReplayImpl)
