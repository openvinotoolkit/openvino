// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "rope_opt.hpp"

#include <algorithm>

#include "common_utils/dispatch_utils.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/primitives/rope.hpp"
#include "primitive_ocl_base.hpp"
#include "utils/jitter.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

constexpr size_t max_rms_heads_per_wg = 32;

size_t get_effective_head_size(const RuntimeParams& params) {
    auto desc = params.typed_desc<rope>();
    size_t head_size = desc->config.head_size;
    if (!desc->config.is_qwen && !desc->config.is_chatglm && !desc->config.is_ltx_video && !params.output_layouts.empty()) {
        const auto& out_ps = params.output_layouts[0].get_partial_shape();
        if (out_ps.rank().is_static() && out_ps.rank().get_length() == 4 && out_ps[3].is_static()) {
            head_size = std::max<size_t>(head_size, static_cast<size_t>(out_ps[3].get_length()));
        }
    }
    return head_size;
}

bool is_plain_rotate_half_mode(const cldnn::rope& desc) {
    return !desc.config.is_qwen && !desc.config.is_chatglm && !desc.config.is_ltx_video && !desc.config.is_interleaved;
}

size_t get_vec_size(const RuntimeParams& params) {
    const auto& input = params.get_input_layout(0);
    const auto& input1 = params.get_input_layout(1);
    auto desc = params.typed_desc<rope>();
    const size_t effective_head_size = get_effective_head_size(params);
    size_t vec_size = 1;
    switch (input.data_type) {
    case ov::element::f16:
    case ov::element::bf16:
        vec_size = 16;
        break;
    case ov::element::f32:
        vec_size = 8;
        break;
    default:
        vec_size = 1;
        break;
    }
    if (desc->config.rotary_ndims % (2 * vec_size) != 0) {
        vec_size = 1;
    }

    const bool cos_sin_f32_on_half_or_bf16 =
        is_plain_rotate_half_mode(*desc) && (input.data_type == ov::element::f16 || input.data_type == ov::element::bf16) && params.input_layouts.size() >= 3 &&
        input1.data_type == ov::element::f32 && params.get_input_layout(2).data_type == ov::element::f32;

    if (params.input_layouts.size() >= 3 && input1.data_type != params.get_input_layout(2).data_type) {
        vec_size = 1;
    } else if (input1.data_type != input.data_type && !cos_sin_f32_on_half_or_bf16) {
        vec_size = 1;
    }

    if (desc->fuse_rms_norm && (effective_head_size == 0 || effective_head_size % (2 * vec_size) != 0)) {
        vec_size = 1;
    }

    if (desc->config.is_interleaved && effective_head_size > desc->config.rotary_ndims && (effective_head_size % vec_size != 0)) {
        vec_size = 1;
    }

    if (desc->config.is_qwen) {
        auto count = desc->config.head_cnt * std::max(desc->config.rotary_ndims / 2UL, desc->config.head_size - desc->config.rotary_ndims);
        if (count % vec_size != 0) {
            vec_size = 1;
        }
    }

    return vec_size;
}

// The fused RMSNorm reduction relies on the non-reversed GWS layout, which is only used when VEC_SIZE > 1.
bool fused_rms_enabled(const RuntimeParams& params) {
    if (!params.typed_desc<rope>()->fuse_rms_norm) {
        return false;
    }
    OPENVINO_ASSERT(get_vec_size(params) > 1, "[GPU] rope: a fused RMSNorm needs the vectorized RoPE kernel");
    return true;
}

class RopeGenerator : public KernelGenerator {
public:
    RopeGenerator() : KernelGenerator("rope_opt") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<rope>();

        auto in_l = params.input_layouts[0];
        const size_t effective_head_size = get_effective_head_size(params);
        const size_t vec_size = get_vec_size(params);
        const auto& device_info = params.get_device_info();
        const bool supports_sg16 =
            device_info.supports_sub_groups() &&
            std::find(device_info.supported_simd_sizes.begin(), device_info.supported_simd_sizes.end(), size_t{16}) != device_info.supported_simd_sizes.end();

        jit.make("HEAD_SIZE", effective_head_size);
        jit.make("ROTARY_NDIMS", desc->config.rotary_ndims);
        jit.make("HALF_ROTARY_NDIMS", desc->config.rotary_ndims / 2);
        jit.make("COS_SIN_TABLE_OFFSET", (desc->config.cos_sin_ndims == (desc->config.rotary_ndims / 2)) ? 0 : desc->config.rotary_ndims / 2);
        jit.make("HEAD_COUNT", desc->config.head_cnt);

        if (effective_head_size > desc->config.rotary_ndims) {
            jit.make("ENABLE_IO_COPY", true);
        }

        if (desc->gather_rank > 0) {
            jit.make("ENABLE_GATHER", true);
            jit.make("GATHER_RANK", desc->gather_rank);
        }

        if (desc->config.slice_stop > desc->config.slice_start) {
            jit.make("ENABLE_SLICE", true);
            jit.make("SLICED_FROM_START", to_code_string(desc->config.slice_start));
        }

        if (desc->config.input_trans0213) {
            jit.make("ENABLE_TRANSPOSE", true);
        }

        if (!desc->config.is_chatglm && (params.input_layouts[1].data_padding.is_dynamic() || params.input_layouts[2].data_padding.is_dynamic())) {
            jit.make("SIN_COS_HAVE_DYNAMIC_PADDINGS", true);
        }

        if (desc->config.is_qwen) {
            jit.make("QWEN", true);
        } else if (desc->config.is_chatglm) {
            if (desc->config.support_2d_rope) {
                jit.make("SUPPORT_2D_ROPE", true);
            }
            if (desc->config.use_rope_cache) {
                jit.make("USE_ROPE_CACHE", true);
            }
            jit.make("CHATGLM", true);
        } else if (desc->config.is_ltx_video) {
            jit.make("LTX_VIDEO", true);
        } else if (desc->config.is_interleaved) {
            jit.make("RotateInterleaved", true);
        } else {
            jit.make("RotateHalf", true);
            if (desc->config.input_interleaved) {
                jit.make("INPUT_INTERLEAVED", true);
            }
            if (vec_size == 1) {
                jit.make("REVERSED_GWS", true);
            } else if (supports_sg16) {
                jit.make("ROPE_SG16", true);
            }
            if (vec_size > 1 && (in_l.data_type == ov::element::f16 || in_l.data_type == ov::element::bf16) && params.input_layouts.size() >= 3 &&
                params.get_input_layout(1).data_type == ov::element::f32 && params.get_input_layout(2).data_type == ov::element::f32) {
                jit.make("COS_SIN_IS_FP32", true);
            }
        }
        jit.make("VEC_SIZE", vec_size);
        if (fused_rms_enabled(params)) {
            const size_t rms_workers = effective_head_size / (2 * vec_size);
            const size_t rotary_workers = desc->config.rotary_ndims / (2 * vec_size);
            const size_t max_wgs = static_cast<size_t>(device_info.max_work_group_size);
            const size_t max_heads_in_wg = std::max<size_t>(1, std::min<size_t>(max_rms_heads_per_wg, max_wgs / rms_workers));
            const bool use_sg_butterfly = supports_sg16 && rms_workers >= 1 && rms_workers <= 16 && ((rms_workers & (rms_workers - 1)) == 0);
            jit.make("FUSE_RMS_NORM", true);
            jit.make("RMS_HAS_GAMMA", desc->rms_has_gamma ? 1 : 0);
            jit.make("RMS_EPSILON", desc->rms_epsilon);
            jit.make("RMS_WORKERS", rms_workers);
            jit.make("ROTARY_WORKERS", rotary_workers);
            jit.make("MAX_RMS_HEADS_PER_WG", max_heads_in_wg);
            if (use_sg_butterfly) {
                jit.make("RMS_USE_SUBGROUP_BUTTERFLY", true);
            }
        }
        if (in_l.data_type == ov::element::bf16) {
            jit.add(make_type_jit_constants("ACCUMULATOR", ov::element::f32));
        } else if (params.get_input_layout(0).data_type != params.get_input_layout(1).data_type) {
            jit.add(make_type_jit_constants("ACCUMULATOR", params.get_input_layout(1).data_type));
        } else {
            jit.add(make_type_jit_constants("ACCUMULATOR", params.get_input_layout(0).data_type));
        }

        return jit;
    }

    Arguments get_arguments_desc(const RuntimeParams& params) const override {
        Arguments args;
        if (params.is_dynamic()) {
            args.push_back({ArgumentDescriptor::Types::SHAPE_INFO, 0});
        }

        auto desc = params.typed_desc<rope>();
        uint32_t num_of_inputs =
            (desc->config.is_chatglm && desc->config.use_rope_cache) || (desc->config.output_trans0213 && desc->config.is_interleaved) ? 2 : 3;

        if (desc->gather_rank > 0) {
            num_of_inputs++;
        }

        for (uint32_t i = 0; i < num_of_inputs; i++) {
            args.push_back({ArgumentDescriptor::Types::INPUT, i});
        }

        if (fused_rms_enabled(params) && desc->rms_has_gamma) {
            args.push_back({ArgumentDescriptor::Types::INPUT, num_of_inputs});
        }

        args.push_back({ArgumentDescriptor::Types::OUTPUT, 0});

        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams* rt_params) {
            auto& wgs = kd.params.workGroups;

            if (!params.is_dynamic()) {
                size_t vec_size = get_vec_size(params);
                auto desc = params.typed_desc<rope>();
                const auto& cfg = desc->config;
                std::vector<std::vector<ChannelName>> dims_by_gws = {{ChannelName::BATCH}, {ChannelName::FEATURE}, {ChannelName::Y, ChannelName::X}};
                const auto& in_l = params.input_layouts[0];
                const auto& out_l = params.output_layouts[0];

                if (cfg.is_qwen) {
                    auto b = extract_channel(ChannelName::BATCH, in_l);
                    auto f = extract_channel(ChannelName::FEATURE, in_l);
                    wgs.global = {b, f, cfg.head_cnt * std::max(cfg.rotary_ndims / 2UL, cfg.head_size - cfg.rotary_ndims) / vec_size};
                } else if (cfg.is_chatglm) {
                    auto b = extract_channel(ChannelName::BATCH, in_l);
                    auto f = extract_channel(ChannelName::FEATURE, in_l);

                    if (cfg.support_2d_rope) {
                        // input  [batch_size, seq_length]
                        // output [batch_size, head_count, seq_length, half_rotary_ndims]
                        wgs.global = {b * cfg.head_cnt, f, cfg.rotary_ndims / 2UL / vec_size};
                    } else {
                        wgs.global = {b, f, cfg.head_cnt * (cfg.rotary_ndims / 2UL) / vec_size};
                    }
                } else if (cfg.is_ltx_video) {
                    auto b = extract_channel(ChannelName::BATCH, in_l);
                    auto f = extract_channel(ChannelName::FEATURE, in_l);
                    wgs.global = {b, f, cfg.rotary_ndims / 2UL / vec_size};
                } else {
                    auto b = extract_channel(ChannelName::BATCH, out_l);
                    auto f = extract_channel(ChannelName::FEATURE, out_l);
                    auto y = extract_channel(ChannelName::Y, out_l);
                    const bool is_fused_rms = fused_rms_enabled(params);
                    const size_t effective_head_size = get_effective_head_size(params);
                    const size_t workers_per_position = is_fused_rms ? effective_head_size / (2 * vec_size) : cfg.rotary_ndims / (2 * vec_size);
                    wgs.global = {b, f, y * workers_per_position};
                    if (cfg.support_3d_rope) {
                        wgs.global = {b, f, workers_per_position};
                    }
                    // reverse gws when RotateHalf and vec_size is one
                    if (!desc->config.is_interleaved && vec_size == 1) {
                        size_t tmp = wgs.global[0];
                        wgs.global[0] = wgs.global[2];
                        wgs.global[2] = tmp;
                    }
                }

                // We need to set the 1st local workgroup size as large as possible for better performance.
                if (fused_rms_enabled(params)) {
                    const size_t rms_workers = get_effective_head_size(params) / (2 * vec_size);
                    const size_t max_wgs = static_cast<size_t>(params.get_device_info().max_work_group_size);
                    const size_t max_heads_in_wg = std::max<size_t>(1, std::min<size_t>(max_rms_heads_per_wg, max_wgs / rms_workers));
                    size_t heads_per_wg = 1;
                    for (size_t heads = std::min(wgs.global[1], max_heads_in_wg); heads > 1; --heads) {
                        if (wgs.global[1] % heads == 0 && heads * rms_workers <= max_wgs) {
                            heads_per_wg = heads;
                            break;
                        }
                    }
                    wgs.local = {1, heads_per_wg, rms_workers};
                } else if (vec_size == 1) {
                    auto get_max_lws = [](size_t gws, size_t max_workgroup_size) -> size_t {
                        size_t val = 1;
                        size_t lws = 1;
                        while (((val + 1) <= max_workgroup_size) && (gws >= (val + 1))) {
                            val += 1;
                            if (gws % val == 0) {
                                lws = val;
                            }
                        }
                        return lws;
                    };

                    const auto& info = params.get_device_info();
                    size_t max_workgroup_size = static_cast<size_t>(info.max_work_group_size);
                    // Each dimension also has to stay within its own limit (CUDA allows at most 64 along z).
                    auto max_lws_for = [&](size_t dim) {
                        return std::min(max_workgroup_size, static_cast<size_t>(info.get_max_work_item_size(dim)));
                    };

                    wgs.local = {1, 1, 1};
                    wgs.local[0] = get_max_lws(wgs.global[0], max_lws_for(0));
                    max_workgroup_size /= wgs.local[0];
                    wgs.local[1] = get_max_lws(wgs.global[1], max_lws_for(1));
                    max_workgroup_size /= wgs.local[1];
                    wgs.local[2] = get_max_lws(wgs.global[2], max_lws_for(2));
                } else {
                    wgs.local = ov::intel_gpu::get_optimal_lws(wgs.global, params.get_device_info(), in_l.format, out_l.format, dims_by_gws);
                }
            }
        }};
    }
};

class RopeOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::RopeOptImpl)

    Stage::Ptr rope = make_stage<RopeGenerator>();

    RopeOptImpl() : PrimitiveImplOCL(RopeOpt::get_type_info_static()) {}
    RopeOptImpl(const program_node& node, const RuntimeParams& params) : RopeOptImpl() {
        add_stage(rope, params);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<RopeOptImpl>(this);
    }
};

}  // namespace

std::unique_ptr<primitive_impl> RopeOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<rope>());
    return std::make_unique<RopeOptImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::rope)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::RopeOptImpl)
