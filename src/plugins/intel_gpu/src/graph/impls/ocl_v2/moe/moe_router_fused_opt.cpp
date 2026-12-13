// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "moe_router_fused_opt.hpp"

#include <array>
#include <cstdint>
#include <limits>
#include <utility>

#include "../common_utils/dispatch_utils.hpp"
#include "../common_utils/jitter.hpp"
#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "intel_gpu/primitives/moe_router_fused.hpp"

namespace ov::intel_gpu::ocl {
namespace {

size_t get_router_subgroup_size(const cldnn::device_info& info) {
    return info.arch >= gpu_arch::xe2 ? 32U : 16U;
}

bool should_use_subgroup_topk(const MoERouterFused::Config& config, const cldnn::device_info& info) {
    if (info.arch < gpu_arch::xe3p) {
        return false;
    }
    const size_t sg_size = get_router_subgroup_size(info);
    return config.num_expert <= 512 && static_cast<size_t>(config.top_k) <= sg_size;
}

// Compute linear [tokens, num_experts] addressing (in_offset, batch_pitch) when expert pitch == 1
// and token rows are evenly strided; returns batch_pitch = -1 when get_input_index() fallback is needed.
std::pair<int32_t, int32_t> compute_router_linear_pitch(const cldnn::layout& input_layout, size_t num_experts) {
    if (input_layout.format != cldnn::format::bfyx || input_layout.data_padding.is_dynamic() || !input_layout.is_static()) {
        return {0, -1};
    }
    const auto& shape = input_layout.get_shape();
    const auto pitches = input_layout.get_pitches();
    const size_t offset = input_layout.get_linear_offset();
    if (offset > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return {0, -1};
    }

    size_t linear_pitch = 0;
    bool ok = false;
    if (shape.size() == 2 && pitches.size() >= 2 && pitches[1] == 1) {
        linear_pitch = pitches[0];
        ok = true;
    } else if (shape.size() == 3 && pitches.size() >= 4 && pitches[2] == 1 && pitches[3] == 1 &&
               (shape[0] <= 1 || pitches[0] == static_cast<ov::Dimension::value_type>(shape[1]) * pitches[1])) {
        linear_pitch = pitches[1];
        ok = true;
    } else if (shape.size() == 4 && pitches.size() >= 4 &&
               (shape[0] <= 1 || pitches[0] == static_cast<ov::Dimension::value_type>(shape[1]) * pitches[1])) {
        if ((shape[2] == 1 && shape[3] == num_experts && pitches[3] == 1) ||
            (shape[3] == 1 && shape[2] == num_experts && pitches[2] == 1 && pitches[3] == 1)) {
            linear_pitch = pitches[1];
            ok = true;
        }
    }

    if (!ok || linear_pitch > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        return {0, -1};
    }
    return {static_cast<int32_t>(offset), static_cast<int32_t>(linear_pitch)};
}

class MoeRouterSoftMaxTopK : public KernelGenerator {
public:
    MoeRouterSoftMaxTopK() : KernelGenerator("moe_router_fused", "softmax_topk") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_router_fused>();
        const auto& dev_info = params.get_device_info();
        jit.make("SOFTMAX_TOPK_ENABLE", 1);
        jit.make("TOP_K", desc->_config.top_k);
        jit.make("VALUE_NUM", desc->_config.num_expert);
        jit.make("MOE_DTYPE", params.get_input_layout(0).data_type == ov::element::f16 ? "half" : "float");
        jit.make("MOE_DTYPE_SIZE", params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4);
        if (should_use_subgroup_topk(desc->_config, dev_info)) {
            jit.make("USE_SUBGROUP_TOPK", 1);
            jit.make("SUBGROUP_SIZE", get_router_subgroup_size(dev_info));
        } else {
            jit.make("USE_SUBGROUP_TOPK", 0);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MoeRouterSigmoidBiasTopK : public KernelGenerator {
public:
    MoeRouterSigmoidBiasTopK() : KernelGenerator("moe_router_fused", "sigmoid_bias_topk") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<moe_router_fused>();
        const auto& dev_info = params.get_device_info();
        jit.make("SIGMOID_BIAS_TOPK_ENABLE", 1);
        jit.make("TOP_K", desc->_config.top_k);
        jit.make("VALUE_NUM", desc->_config.num_expert);
        jit.make("MOE_DTYPE", params.get_input_layout(0).data_type == ov::element::f16 ? "half" : "float");
        jit.make("MOE_DTYPE_SIZE", params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4);
        if (should_use_subgroup_topk(desc->_config, dev_info)) {
            jit.make("USE_SUBGROUP_TOPK", 1);
            jit.make("SUBGROUP_SIZE", get_router_subgroup_size(dev_info));
        } else {
            jit.make("USE_SUBGROUP_TOPK", 0);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {}};
    }
};

class MoeRouterFusedImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::MoeRouterFusedImpl)

    Stage::Ptr softmax_topk = make_stage<MoeRouterSoftMaxTopK>();
    Stage::Ptr sigmoid_bias_topk = make_stage<MoeRouterSigmoidBiasTopK>();

    MoeRouterFusedImpl() : PrimitiveImplOCL(MoeRouterFusedOpt::get_type_info_static()) {}
    MoeRouterFusedImpl(const program_node& node, const RuntimeParams& params) : MoeRouterFusedImpl() {
        auto desc = params.typed_desc<moe_router_fused>();
        if (desc->_config.routing_type == MoERouterFused::RoutingType::SOFTMAX) {
            add_stage(softmax_topk, params);
        } else {
            OPENVINO_ASSERT(desc->_config.routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS, "Unsupported routing type");
            add_stage(sigmoid_bias_topk, params);
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<MoeRouterFusedImpl>(this);
    }

    void update(cldnn::primitive_inst& inst, const RuntimeParams& impl_params) override {
        const auto desc = impl_params.typed_desc<moe_router_fused>();
        const auto& dev_info = impl_params.get_device_info();
        if (should_use_subgroup_topk(desc->_config, dev_info) && !impl_params.input_layouts.empty()) {
            const auto& in_layout = !inst.dependencies().empty()
                                        ? inst.dependencies()[0].first->get_impl_params()->get_output_layout(inst.dependencies()[0].second)
                                        : impl_params.get_input_layout(0);
            const auto [in_off, batch_pitch] = compute_router_linear_pitch(in_layout, desc->_config.num_expert);
            (void)in_off;
            if (batch_pitch >= 0) {
                _shape_info_synced = false;
                return;
            }
        }
        inst.update_shape_info_tensor(impl_params);
        _shape_info_synced = true;
    }

    cldnn::event::ptr execute(const std::vector<cldnn::event::ptr>& events, cldnn::primitive_inst& instance) override {
        kernel_dump_info.clear_entries();

        cldnn::stream& stream = instance.get_network().get_stream();
        auto desc = instance.get_typed_desc<moe_router_fused>();
        const auto& config = desc->_config;

        // Determine token count from input layout
        auto input_mem = instance.input_memory_ptr(0);
        auto input_layout = instance.dependencies()[0].first->get_impl_params()->get_output_layout(instance.dependencies()[0].second);
        auto input_shape = input_layout.get_shape();
        size_t token_num = input_shape[0];
        if (input_shape.size() >= 3) {
            token_num = input_shape[0] * input_shape[1];
        }
        size_t lws_size = config.num_expert;

        // Select routing stage and build inputs
        Stage* routing_stage = nullptr;
        std::array<memory::ptr, 3> inputs{};
        size_t num_inputs = 0;
        if (config.routing_type == MoERouterFused::RoutingType::SOFTMAX) {
            routing_stage = softmax_topk.get();
            inputs[0] = input_mem;
            num_inputs = 1;
        } else {
            OPENVINO_ASSERT(config.routing_type == MoERouterFused::RoutingType::SIGMOID_BIAS, "Unsupported routing type");
            routing_stage = sigmoid_bias_topk.get();
            inputs[0] = input_mem;
            inputs[1] = instance.input_memory_ptr(1);
            inputs[2] = instance.input_memory_ptr(2);
            num_inputs = 3;
        }

        // Kernel signature: (input, output_index, output_weights)
        // MoERouterFused outputs: 0 = topk_weights, 1 = topk_indices
        auto topk_weights_mem = instance.output_memory_ptr(0);
        auto topk_indices_mem = instance.output_memory_ptr(1);

        const auto& dev_info = instance.get_network().get_engine().get_device_info();
        const bool use_sg_topk = should_use_subgroup_topk(config, dev_info);
        int32_t in_offset_s32 = 0;
        int32_t batch_pitch_s32 = -1;
        if (use_sg_topk) {
            std::tie(in_offset_s32, batch_pitch_s32) = compute_router_linear_pitch(input_layout, config.num_expert);
        }
        if (is_dynamic() && (!use_sg_topk || batch_pitch_s32 < 0) && !_shape_info_synced) {
            instance.update_shape_info_tensor(*instance.get_impl_params());
            _shape_info_synced = true;
        }

        // Build kernel arguments manually (same as execute_stage in moe_3gemm)
        cldnn::kernel_arguments_data args;
        cldnn::kernel_arguments_desc kargs_desc;

        if (is_dynamic()) {
            kargs_desc.arguments.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
            args.shape_info = instance.shape_info_memory_ptr();
        }

        for (uint32_t i = 0; i < static_cast<uint32_t>(num_inputs); i++) {
            kargs_desc.arguments.push_back({ArgumentDescriptor::Types::INPUT, i});
            args.inputs.push_back(inputs[i]);
        }
        // Kernel outputs: first = indices (u32), second = weights (f16/f32)
        kargs_desc.arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 0});
        args.outputs.push_back(topk_indices_mem);
        kargs_desc.arguments.push_back({ArgumentDescriptor::Types::OUTPUT, 1});
        args.outputs.push_back(topk_weights_mem);

        cldnn::scalars_desc scalar_desc;
        if (use_sg_topk) {
            scalar_desc.resize(3);
            kargs_desc.arguments.push_back({ArgumentDescriptor::Types::SCALAR, 0});
            scalar_desc[0].t = ScalarDescriptor::Types::UINT32;
            scalar_desc[0].v.u32 = static_cast<uint32_t>(token_num);
            kargs_desc.arguments.push_back({ArgumentDescriptor::Types::SCALAR, 1});
            scalar_desc[1].t = ScalarDescriptor::Types::INT32;
            scalar_desc[1].v.s32 = in_offset_s32;
            kargs_desc.arguments.push_back({ArgumentDescriptor::Types::SCALAR, 2});
            scalar_desc[2].t = ScalarDescriptor::Types::INT32;
            scalar_desc[2].v.s32 = batch_pitch_s32;
            args.scalars = &scalar_desc;
        }

        stream.set_arguments(*routing_stage->kernel, kargs_desc, args);
        if (use_sg_topk) {
            const size_t sg_size = get_router_subgroup_size(dev_info);
            size_t tokens_per_wg = 1;
            if (token_num >= 64) {
                tokens_per_wg = 8;
            } else if (token_num >= 4) {
                tokens_per_wg = 4;
            } else {
                tokens_per_wg = std::max<size_t>(1, token_num);
            }
            const size_t padded_tokens = std::max<size_t>(1, ((token_num + tokens_per_wg - 1) / tokens_per_wg) * tokens_per_wg);
            kargs_desc.workGroups.global = {sg_size, padded_tokens};
            kargs_desc.workGroups.local = {sg_size, tokens_per_wg};
        } else {
            kargs_desc.workGroups.global = {token_num, lws_size};
            kargs_desc.workGroups.local = {1, lws_size};
        }

        kernel_dump_info.add_entry_point(routing_stage->kernel->get_id());

        return stream.enqueue_kernel(*routing_stage->kernel, kargs_desc, {}, events, instance.needs_completion_event());
    }

private:
    bool _shape_info_synced = false;
};

}  // namespace

std::unique_ptr<primitive_impl> MoeRouterFusedOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<moe_router_fused>());
    return std::make_unique<MoeRouterFusedImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::moe_router_fused)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::MoeRouterFusedImpl)
