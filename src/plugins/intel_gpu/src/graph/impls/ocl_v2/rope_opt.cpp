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

// RotateHalf and RotateInterleaved take the head width from the data: fusions such as RoPEFusionGPTNEOX leave
// config.head_size unset, and RoPEFusionIOSlicing keeps it while widening the input to the whole head.
void add_head_size_jit(const RuntimeParams& params, JitConstants& jit) {
    const auto& config = params.typed_desc<rope>()->config;
    bool has_tail = config.head_size > config.rotary_ndims;
    if (config.is_qwen || config.is_chatglm || config.is_ltx_video) {
        jit.make("HEAD_SIZE", config.head_size);
    } else {
        const auto& out_shape = params.get_output_layout(0).get_partial_shape();
        const auto& head_dim = out_shape[out_shape.size() - 1];
        if (head_dim.is_static()) {
            jit.make("HEAD_SIZE", head_dim.get_length());
            has_tail = static_cast<size_t>(head_dim.get_length()) > config.rotary_ndims;
        } else {
            // The shape-agnostic kernel serves every head width, so it copies whatever tail the runtime shape has.
            // The last axis of a rank-3 RoPE (support_3d_rope) is Y in bfyx.
            jit.make("HEAD_SIZE", out_shape.size() == 3 ? "OUTPUT_SIZE_Y" : "OUTPUT_SIZE_X");
            has_tail = true;
        }
    }
    if (has_tail) {
        jit.make("ENABLE_IO_COPY", true);
        if (params.get_input_layout(0).data_type != params.get_output_layout(0).data_type) {
            jit.make("IO_COPY_CONVERT", true);
        }
    }
}

// On a device with sub-groups (see use_rms_sub_group()), heads of at most this many work items reduce the fused RMSNorm
// with sub-group shuffles and can share a workgroup; other heads take one workgroup each and reduce in local memory
// (see rope_opt.cl).
constexpr size_t rms_sub_group_size = 16;

// The fused RMSNorm reduction relies on the non-reversed GWS layout, which is only used when VEC_SIZE > 1.
bool fused_rms_enabled(const RuntimeParams& params) {
    if (!params.typed_desc<rope>()->fuse_rms_norm) {
        return false;
    }
    OPENVINO_ASSERT(get_vec_size(params) > 1, "[GPU] rope: a fused RMSNorm needs the vectorized RoPE kernel");
    return true;
}

// Whether the fused RMSNorm of a head with rms_workers work items reduces with sub-group shuffles. On a device without
// sub-groups every head takes one workgroup and reduces in local memory instead, so the JIT constants and the dispatch
// must both decide with this function.
bool use_rms_sub_group(const RuntimeParams& params, size_t rms_workers) {
    return rms_workers <= rms_sub_group_size && params.get_device_info().supports_sub_groups();
}

class RopeGenerator : public KernelGenerator {
public:
    RopeGenerator() : KernelGenerator("rope_opt") {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = KernelGenerator::get_jit_constants(params);
        auto desc = params.typed_desc<rope>();

        auto in_l = params.input_layouts[0];
        add_head_size_jit(params, jit);
        jit.make("ROTARY_NDIMS", desc->config.rotary_ndims);
        jit.make("HALF_ROTARY_NDIMS", desc->config.rotary_ndims / 2);
        jit.make("COS_SIN_TABLE_OFFSET", (desc->config.cos_sin_ndims == (desc->config.rotary_ndims / 2)) ? 0 : desc->config.rotary_ndims / 2);
        jit.make("HEAD_COUNT", desc->config.head_cnt);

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
            if (use_rms_sub_group(params, rms_workers)) {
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
                    if (use_rms_sub_group(params, rms_workers)) {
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
