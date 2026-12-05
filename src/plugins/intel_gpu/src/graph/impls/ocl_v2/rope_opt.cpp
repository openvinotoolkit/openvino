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

bool is_rotate_half_mode(const ov::op::internal::RoPE::Config& cfg) {
    return !cfg.is_qwen && !cfg.is_chatglm && !cfg.is_ltx_video && !cfg.is_interleaved;
}

bool is_fp32_cos_sin_mixed(const RuntimeParams& params) {
    if (params.input_layouts.size() <= 2) {
        return false;
    }
    const auto& input = params.get_input_layout(0);
    const auto& input1 = params.get_input_layout(1);
    const auto& input2 = params.get_input_layout(2);
    const auto& output = params.get_output_layout(0);
    return (input.data_type == ov::element::f16 || input.data_type == ov::element::bf16) && output.data_type == input.data_type &&
           input1.data_type == ov::element::f32 && input2.data_type == ov::element::f32;
}

size_t get_vec_size(const RuntimeParams& params) {
    const auto& input = params.get_input_layout(0);
    const auto& input1 = params.get_input_layout(1);
    const auto& output = params.get_output_layout(0);
    const auto input2_dt = params.input_layouts.size() > 2 ? params.get_input_layout(2).data_type : input1.data_type;
    auto desc = params.typed_desc<rope>();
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

    if (output.data_type != input.data_type) {
        vec_size = 1;
    }

    // Vectorize f16/bf16 input0 with f32 cos/sin on RotateHalf and QWEN branches;
    // keep scalar fallback for other mixed-precision combinations or modes.
    if (input1.data_type != input.data_type || input2_dt != input.data_type) {
        if (!((is_rotate_half_mode(desc->config) || desc->config.is_qwen) && is_fp32_cos_sin_mixed(params))) {
            vec_size = 1;
        }
    }

    if (desc->config.is_qwen) {
        auto count = desc->config.head_cnt * std::max(desc->config.rotary_ndims / 2UL, desc->config.head_size - desc->config.rotary_ndims);
        if (count % vec_size != 0) {
            vec_size = 1;
        }
    }

    return vec_size;
}

bool fused_rms_enabled(const RuntimeParams& params) {
    if (!params.typed_desc<rope>()->fuse_rms_norm) {
        return false;
    }
    OPENVINO_ASSERT(get_vec_size(params) > 1, "[GPU] rope: a fused RMSNorm needs the vectorized RoPE kernel");
    return true;
}

bool supports_simd16(const RuntimeParams& params) {
    const auto& info = params.get_device_info();
    return info.supports_intel_required_subgroup_size &&
           std::find(info.supported_simd_sizes.begin(), info.supported_simd_sizes.end(), 16UL) != info.supported_simd_sizes.end();
}

bool use_rms_subgroup_reduce(const RuntimeParams& params) {
    if (!fused_rms_enabled(params)) {
        return false;
    }
    const auto& info = params.get_device_info();
    if (!info.supports_intel_subgroups || !supports_simd16(params)) {
        return false;
    }
    const size_t rms_workers = params.typed_desc<rope>()->config.rotary_ndims / (2 * get_vec_size(params));
    const bool is_pow2 = rms_workers > 0 && (rms_workers & (rms_workers - 1)) == 0;
    return is_pow2 && rms_workers <= 16;
}

size_t get_rms_slm_size(const RuntimeParams& params) {
    const size_t rms_workers = params.typed_desc<rope>()->config.rotary_ndims / (2 * get_vec_size(params));
    const size_t max_wg_size = static_cast<size_t>(params.get_device_info().max_work_group_size);
    return std::min(max_wg_size, std::max<size_t>(256UL, rms_workers));
}

class RopeGenerator : public KernelGenerator {
public:
    RopeGenerator() : KernelGenerator("rope_opt") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<rope>();

        auto in_l = params.input_layouts[0];
        jit.make("HEAD_SIZE", desc->config.head_size);
        jit.make("ROTARY_NDIMS", desc->config.rotary_ndims);
        jit.make("HALF_ROTARY_NDIMS", desc->config.rotary_ndims / 2);
        jit.make("COS_SIN_TABLE_OFFSET", (desc->config.cos_sin_ndims == (desc->config.rotary_ndims / 2)) ? 0 : desc->config.rotary_ndims / 2);
        jit.make("HEAD_COUNT", desc->config.head_cnt);

        if (desc->config.head_size > desc->config.rotary_ndims) {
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

        const size_t vec_size = get_vec_size(params);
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
            jit.make("REVERSED_GWS", true);
        }
        jit.make("VEC_SIZE", vec_size);
        if (vec_size > 1 && is_fp32_cos_sin_mixed(params)) {
            jit.make("COS_SIN_IS_FP32", true);
        }
        if ((is_rotate_half_mode(desc->config) && vec_size == 16 && supports_simd16(params)) || use_rms_subgroup_reduce(params)) {
            jit.make("REQD_SUBGROUP_SIZE_16", true);
        }
        if (fused_rms_enabled(params)) {
            const size_t rms_workers = desc->config.rotary_ndims / (2 * vec_size);
            jit.make("FUSE_RMS_NORM", true);
            jit.make("RMS_EPSILON", desc->rms_epsilon);
            jit.make("RMS_WORKERS", rms_workers);
            if (use_rms_subgroup_reduce(params)) {
                jit.make("FUSE_RMS_SUBGROUP_REDUCE", true);
            } else {
                jit.make("RMS_SLM_SIZE", get_rms_slm_size(params));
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

        if (fused_rms_enabled(params)) {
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
                    const size_t z = cfg.support_3d_rope ? (cfg.rotary_ndims / 2UL / vec_size) : (y * cfg.rotary_ndims / 2UL / vec_size);
                    if (cfg.is_interleaved) {
                        wgs.global = {b, f, z};
                    } else {
                        // RotateHalf always uses REVERSED_GWS so dim 0 walks contiguous head elements
                        // and dim 1 walks contiguous heads within the same token/subgroup.
                        wgs.global = {z, f, b};
                    }
                }

                // We need to set the 1st local workgroup size as large as possible for better performance.
                if (is_rotate_half_mode(cfg) && vec_size > 1) {
                    const size_t head_workers = cfg.rotary_ndims / (2UL * vec_size);
                    const size_t max_wg_size = static_cast<size_t>(params.get_device_info().max_work_group_size);
                    size_t max_lws = std::min<size_t>(256UL, max_wg_size);
                    if (fused_rms_enabled(params) && !use_rms_subgroup_reduce(params)) {
                        max_lws = std::min(max_lws, get_rms_slm_size(params));
                        if (head_workers > max_lws) {
                            max_lws = std::min(max_wg_size, head_workers);
                        }
                    }

                    const size_t total_gws = wgs.global[0] * wgs.global[1] * wgs.global[2];
                    const size_t eu_count = std::max<size_t>(1UL, static_cast<size_t>(params.get_device_info().execution_units_count));
                    if (total_gws < max_lws * eu_count && total_gws > 128UL && head_workers <= 128UL) {
                        max_lws = std::min<size_t>(128UL, max_lws);
                    }

                    auto pick_divisor = [](size_t g, size_t limit, size_t step) -> size_t {
                        if (g == 0 || limit < step || g % step != 0) {
                            return 1;
                        }
                        const size_t max_k = std::min(g / step, limit / step);
                        for (size_t k = max_k; k >= 1; --k) {
                            if ((g / step) % k == 0) {
                                return k * step;
                            }
                        }
                        return step;
                    };

                    const size_t dim0_step = (fused_rms_enabled(params) || head_workers <= max_lws) ? head_workers : 1UL;
                    wgs.local = {1, 1, 1};
                    wgs.local[0] = pick_divisor(wgs.global[0], max_lws, dim0_step);
                    wgs.local[1] = pick_divisor(wgs.global[1], max_lws / wgs.local[0], 1);
                    wgs.local[2] = pick_divisor(wgs.global[2], max_lws / (wgs.local[0] * wgs.local[1]), 1);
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

                    size_t max_workgroup_size = static_cast<size_t>(params.get_device_info().max_work_group_size);

                    wgs.local = {1, 1, 1};
                    wgs.local[0] = get_max_lws(wgs.global[0], max_workgroup_size);
                    max_workgroup_size /= wgs.local[0];
                    wgs.local[1] = get_max_lws(wgs.global[1], max_workgroup_size);
                    max_workgroup_size /= wgs.local[1];
                    wgs.local[2] = get_max_lws(wgs.global[2], max_workgroup_size);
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
