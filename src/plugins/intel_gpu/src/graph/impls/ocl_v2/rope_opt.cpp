// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
#include "rope_opt.hpp"

#include <array>

#include "common_utils/dispatch_utils.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/primitives/rope.hpp"
#include "primitive_ocl_base.hpp"
#include "rope_inst.h"
#include "utils/jitter.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {
namespace {

bool is_supported_fused_rms_config(const ov::op::internal::RoPE::Config& cfg) {
    return !cfg.is_qwen && !cfg.is_chatglm && !cfg.is_ltx_video && !cfg.is_interleaved && !cfg.input_interleaved &&
           !cfg.output_trans0213 && !cfg.support_2d_rope && !cfg.support_3d_rope && cfg.slice_start == 0 &&
           cfg.slice_stop == 0 && cfg.gather_position_arg_id == 0;
}

size_t get_vec_size(const RuntimeParams& params) {
    const auto& input = params.get_input_layout(0);
    const auto& input1 = params.get_input_layout(1);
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

    // Some models use f32 precision for input1 (cos) and input2 (sin) for better accuracy.
    // If input0 is not f32, we set vec_size as 1 for simple type conversion.
    if (input1.data_type == ov::element::f32 && input.data_type != input1.data_type) {
        vec_size = 1;
    }

    if (desc->config.is_qwen) {
        // One work item per VEC_SIZE rotated pairs of a head; the same items copy the unrotated tail.
        auto count = desc->config.head_cnt * (desc->config.rotary_ndims / 2UL);
        if (count % vec_size != 0) {
            vec_size = 1;
        }
    }

    return vec_size;
}

// RotateHalf and RotateInterleaved take the head width from the data: fusions such as RoPEFusionGPTNEOX set
// config.head_size to rotary_ndims, and RoPEFusionIOSlicing keeps it while widening the input to the whole head.
size_t get_head_size(const RuntimeParams& params) {
    const auto desc = params.typed_desc<rope>();
    const auto& config = desc->config;
    if (config.is_qwen || config.is_chatglm || config.is_ltx_video) {
        return config.head_size;
    }
    const auto& out_shape = params.get_output_layout(0).get_partial_shape();
    if (out_shape.rank().is_static() && out_shape.size() > 0 && out_shape[out_shape.size() - 1].is_static()) {
        return static_cast<size_t>(out_shape[out_shape.size() - 1].get_length());
    }
    if (desc->fuse_rms_norm && params.input_layouts.size() >= 4) {
        const auto& gamma_shape = params.get_input_layout(3).get_partial_shape();
        if (gamma_shape.is_static()) {
            return ov::shape_size(gamma_shape.to_shape());
        }
    }
    return config.head_size;
}

// Heads of at most this many work items reduce the fused RMSNorm with sub-group shuffles and can share a workgroup;
// larger heads take one workgroup each and reduce in local memory (see rope_opt.cl).
constexpr size_t rms_sub_group_size = 16;

// The fused RMSNorm reduction relies on the non-reversed GWS layout, which is only used when VEC_SIZE > 1.
bool fused_rms_enabled(const RuntimeParams& params) {
    const auto desc = params.typed_desc<rope>();
    if (!desc->fuse_rms_norm) {
        return false;
    }
    const auto& cfg = desc->config;
    OPENVINO_ASSERT(is_supported_fused_rms_config(cfg), "[GPU] rope: fused RMSNorm is only supported for RotateHalf RoPE");
    OPENVINO_ASSERT(get_vec_size(params) > 1, "[GPU] rope: a fused RMSNorm needs the vectorized RoPE kernel");
    const size_t head_size = get_head_size(params);
    OPENVINO_ASSERT(cfg.rotary_ndims > 0 && head_size >= cfg.rotary_ndims,
                    "[GPU] rope: fused RMSNorm requires head_size >= rotary_ndims > 0");
    if (params.input_layouts.size() >= 4) {
        const auto& gamma_shape = params.get_input_layout(3).get_partial_shape();
        OPENVINO_ASSERT(!gamma_shape.is_static() || ov::shape_size(gamma_shape.to_shape()) == head_size,
                        "[GPU] rope: fused RMSNorm gamma element count must match head_size");
    }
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
        const auto head_size = get_head_size(params);
        jit.make("HEAD_SIZE", head_size);
        jit.make("ROTARY_NDIMS", desc->config.rotary_ndims);
        jit.make("HALF_ROTARY_NDIMS", desc->config.rotary_ndims / 2);
        jit.make("COS_SIN_TABLE_OFFSET", (desc->config.cos_sin_ndims == (desc->config.rotary_ndims / 2)) ? 0 : desc->config.rotary_ndims / 2);
        jit.make("HEAD_COUNT", desc->config.head_cnt);

        if (head_size > desc->config.rotary_ndims) {
            jit.make("ENABLE_IO_COPY", true);
            if (params.get_input_layout(0).data_type != params.get_output_layout(0).data_type) {
                jit.make("IO_COPY_CONVERT", true);
            }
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
            if (get_vec_size(params) == 1) {
                jit.make("REVERSED_GWS", true);
            }
        }
        jit.make("VEC_SIZE", get_vec_size(params));
        if (fused_rms_enabled(params)) {
            // The work items of one head are adjacent along gws[2] in one workgroup.
            const size_t rms_workers = desc->config.rotary_ndims / (2 * get_vec_size(params));
            jit.make("FUSE_RMS_NORM", true);
            jit.make("RMS_EPSILON", desc->rms_epsilon);
            jit.make("RMS_WORKERS", rms_workers);
            if (rms_workers <= rms_sub_group_size) {
                jit.make("RMS_SUB_GROUP_SIZE", rms_sub_group_size);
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
                    wgs.global = {b, f, cfg.head_cnt * (cfg.rotary_ndims / 2UL) / vec_size};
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
                    wgs.global = {b, f, y * cfg.rotary_ndims / 2UL / vec_size};
                    if (cfg.support_3d_rope) {
                        wgs.global = {b, f, cfg.rotary_ndims / 2UL / vec_size};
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
                    // A head's work items share a workgroup for the RMS reduction. One head per workgroup leaves most
                    // SIMD lanes idle when a head has only a few work items, so heads reduced with sub-group shuffles
                    // are packed into one sub-group: first whole heads along gws[2], then along gws[1], which holds
                    // the heads when the input is laid out as [tokens, heads, 1, head_size].
                    const size_t rms_workers = cfg.rotary_ndims / (2 * vec_size);
                    size_t heads_along_2 = 1;
                    size_t heads_along_1 = 1;
                    if (rms_workers <= rms_sub_group_size) {
                        const auto largest_divisor = [](size_t count, size_t limit) {
                            size_t best = 1;
                            for (size_t n = 2; n <= std::min(count, limit); ++n) {
                                if (count % n == 0) {
                                    best = n;
                                }
                            }
                            return best;
                        };
                        heads_along_2 = largest_divisor(wgs.global[2] / rms_workers, rms_sub_group_size / rms_workers);
                        heads_along_1 = largest_divisor(wgs.global[1], rms_sub_group_size / (heads_along_2 * rms_workers));
                    }
                    wgs.local = {1, heads_along_1, heads_along_2 * rms_workers};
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

bool RopeOpt::validate_impl(const program_node& node) const {
    static constexpr std::array supported_fmts = {
        format::bfyx,
    };

    static constexpr std::array supported_types = {
        ov::element::f32,
        ov::element::f16,
        ov::element::bf16,
    };

    const auto& in0_layout = node.get_input_layout(0);
    const auto& out_layout = node.get_output_layout(0);
    if (!one_of(in0_layout.format, supported_fmts) || !one_of(out_layout.format, supported_fmts)) {
        return false;
    }

    if (!one_of(in0_layout.data_type, supported_types) || !one_of(out_layout.data_type, supported_types)) {
        return false;
    }

    const auto& desc = node.as<rope>().get_primitive();
    if (desc->fuse_rms_norm) {
        const auto& cfg = desc->config;
        if (!is_supported_fused_rms_config(cfg) || cfg.rotary_ndims == 0 ||
            in0_layout.data_type == ov::element::bf16 || out_layout.data_type != in0_layout.data_type ||
            node.get_dependencies().size() < 4) {
            return false;
        }
        const auto& cos_layout = node.get_input_layout(1);
        const auto& sin_layout = node.get_input_layout(2);
        const auto& gamma_layout = node.get_input_layout(3);
        if (cos_layout.data_type != in0_layout.data_type || sin_layout.data_type != in0_layout.data_type ||
            !one_of(gamma_layout.format, supported_fmts) || static_cast<bool>(gamma_layout.data_padding) ||
            gamma_layout.data_type == ov::element::bf16 || !one_of(gamma_layout.data_type, supported_types)) {
            return false;
        }
        const size_t vec_size = in0_layout.data_type == ov::element::f16 ? 16 : 8;
        if (cfg.rotary_ndims % (2 * vec_size) != 0) {
            return false;
        }
        const size_t rms_workers = cfg.rotary_ndims / (2 * vec_size);
        const auto max_wgs = static_cast<size_t>(node.get_program().get_engine().get_device_info().max_work_group_size);
        if (rms_workers > max_wgs) {
            return false;
        }
        const auto& out_shape = out_layout.get_partial_shape();
        const auto& gamma_shape = gamma_layout.get_partial_shape();
        size_t head_size = cfg.head_size;
        if (out_shape.rank().is_static() && out_shape.size() > 0 && out_shape[out_shape.size() - 1].is_static()) {
            head_size = static_cast<size_t>(out_shape[out_shape.size() - 1].get_length());
            if (gamma_shape.is_static() && ov::shape_size(gamma_shape.to_shape()) != head_size) {
                return false;
            }
        } else if (gamma_shape.is_static()) {
            head_size = ov::shape_size(gamma_shape.to_shape());
        }
        if (head_size < cfg.rotary_ndims) {
            return false;
        }
    }

    return true;
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::rope)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::RopeOptImpl)
