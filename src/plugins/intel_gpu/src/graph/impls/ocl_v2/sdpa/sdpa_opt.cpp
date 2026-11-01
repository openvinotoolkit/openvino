// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
// Put this file at first to avoid incorrect header files includes order.
// For example, intel_gpu/runtime/utils.hpp will causes compiling error in hash<dnnl::impl::primitive_hashing::key_t>
#include "sdpa_gen_micro.hpp"
#include "sdpa_gen_ocl.hpp"
#include "sdpa_gen_ocl_decode.hpp"
// clang-format on

#include "sdpa_opt.hpp"

#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
#include "kv_cache_inst.h"
#include "openvino/core/partial_shape.hpp"
#include "primitive_inst.h"
#include "scaled_dot_product_attention_inst.h"
#include "sdpa_base.hpp"
#include "sdpa_gen_opt.hpp"

using namespace cldnn;

namespace ov::intel_gpu::ocl {

namespace {

// Decode with grouped-query heads stacked as query rows has 3-4 rows per KV head on common models.
// Single-token kernel reads the keys once per row (Arc B390, 4K keys: +0.3% at 6 rows, -9% at 8, -26% at 16).
constexpr int64_t max_single_token_rows = 4;

// Several query rows stay on the multi-token kernels where the single-token stages are not exact for them:
// per-channel compressed KV needs the micro kernel, every key partition adds the sink to its softmax sum,
// the finalization stage merges at most get_max_partitions_num() partitions, and the query's local memory is K wide
// while its loads and the output reduction use the V width.
bool single_token_supports_query_rows(const RuntimeParams& params) {
    return !SDPAOpt::has_per_channel_compressed_kv(params) && !params.typed_desc<scaled_dot_product_attention>()->has_sink_input &&
           get_partitions_num(params, SDPAStage::SINGLE_TOKEN) <= get_max_partitions_num() &&
           SDPABase::get_effective_v_head_size(params) <= SDPABase::get_effective_k_head_size(params);
}

bool use_multi_token_stage(const RuntimeParams& params) {
    const auto query_rows = get_target_seq_len(params);
    return query_rows > max_single_token_rows || (query_rows > 1 && !single_token_supports_query_rows(params));
}

// Micro single-token kernel has no key partitions, so it is used for one query row only.
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
bool single_query_row(const RuntimeParams& params) {
    return get_target_seq_len(params) <= 1;
}
#endif

}  // namespace

bool SDPAOpt::has_per_channel_compressed_kv(const kernel_impl_params& params) {
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    if (!desc->is_kv_compressed) {
        return false;
    }

    const auto data_inputs_num = get_data_inputs_num(*desc);
    const auto is_per_channel_scale = [&params](size_t scale_idx) {
        const auto& shape = params.input_layouts[scale_idx].get_partial_shape();
        return shape.rank().is_static() && shape.rank().get_length() == 4 && shape[2].is_static() && shape[2].get_length() == 1 && shape[3].is_static() &&
               shape[3].get_length() > 1;
    };
    return is_per_channel_scale(data_inputs_num) || is_per_channel_scale(data_inputs_num + 1);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
// Knob (OV_GPU_ENABLE_SDPA_MICRO=0): every DPAS SDPA kernel off, sdpa_ocl as well as sdpa_micro (the name predates
// sdpa_ocl), so the op runs the OCL sdpa_opt kernels, for accuracy A/B without rebuilding.
bool dpas_sdpa_enabled(const RuntimeParams& params) {
    if (!params.get_program().get_config().get_enable_sdpa_micro()) {
        GPU_DEBUG_TRACE_DETAIL << "[GPU] DPAS SDPA kernels (sdpa_ocl, sdpa_micro) DISABLED via OV_GPU_ENABLE_SDPA_MICRO=0; "
                                  "falling back to OCL sdpa_opt kernel.\n";
        return false;
    }
    return true;
}
}  // namespace
#endif

class SDPAOptImpl : public SDPAImplBase {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::SDPAOptImpl)

    // The micro-kernel stage (SDPAMicroGenerator) dispatches based on subsequence_begins/max_context_len contents
    bool supports_replay() const override {
        return false;
    }

    static constexpr bool indirect = true;
    static constexpr bool prefill = true;

    Stage::Ptr indirect_single_token = make_stage<SDPAOptGeneratorSingleToken>(indirect);
    Stage::Ptr regular_single_token = make_stage<SDPAOptGeneratorSingleToken>(!indirect);

    Stage::Ptr indirect_multi_tokens = make_stage<SDPAOptGeneratorMultiToken>(indirect);
    Stage::Ptr regular_multi_tokens = make_stage<SDPAOptGeneratorMultiToken>(!indirect);

    Stage::Ptr indirect_finalization = make_stage<SDPAOptGeneratorFinalization>(indirect);
    Stage::Ptr regular_finalization = make_stage<SDPAOptGeneratorFinalization>(!indirect);

    // The DPAS kernels. Both types exist in every impl, because a loaded or cloned impl is default-constructed and
    // only gets _order (indices into _stages) back; the params ctor adds one lane's pair and everything after that
    // reads has_stage(), never the environment. The sdpa_ocl pair comes first so it keeps indices 6/7.
    // Created only with oneDNN; has_stage() of a null stage is false.
    Stage::Ptr ocl_single_token;
    Stage::Ptr ocl_multi_tokens;
    Stage::Ptr micro_single_token;
    Stage::Ptr micro_multi_tokens;

    SDPAOptImpl() : SDPAImplBase(SDPAOpt::get_type_info_static()) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        ocl_single_token = make_stage<SDPAOclGenerator>(!prefill);
        ocl_multi_tokens = make_stage<SDPAOclGenerator>(prefill);
        micro_single_token = make_stage<SDPAMicroGenerator>(!prefill);
        micro_multi_tokens = make_stage<SDPAMicroGenerator>(prefill);
#endif
    }
    explicit SDPAOptImpl(const RuntimeParams& impl_param) : SDPAOptImpl() {
        auto params = SDPABase::requires_shape_canonicalization(impl_param) ? SDPABase::static_canonicalize_shapes(impl_param) : impl_param;
        // sdpa_ocl on the lane sdpa_ocl_selected() picks (Xe2+ XMX today; xe_hpg only with TEST_USE_SDPA_OCL_HPG=1 once the
        // kernels exist), sdpa_micro elsewhere. No fallback from one to the other: where the lane's kernel is
        // refused, the opt kernels run.
        bool ocl_lane = cldnn::paged_attention::sdpa_ocl_selected(params.get_device_info());
#ifdef ENABLE_ONEDNN_FOR_GPU
        // TEMP(S9): xe_hpg only. While the SG8 kernels are being brought up, an op sdpa_ocl refuses (SDPAOclGenerator::supported(),
        // i.e. its tier is not ready) keeps the sdpa_micro lane instead of the opt kernels, exactly as with TEST_USE_SDPA_OCL_HPG
        // off. Remove at the default flip (docs "no cross-lane fallback").
        if (ocl_lane && params.get_device_info().arch == gpu_arch::xe_hpg && !SDPAOclGenerator::supported(params)) {
            ocl_lane = false;
        }
#endif
#ifdef ENABLE_ONEDNN_FOR_GPU
        Stage::Ptr& dpas_single_token = ocl_lane ? ocl_single_token : micro_single_token;
        Stage::Ptr& dpas_multi_tokens = ocl_lane ? ocl_multi_tokens : micro_multi_tokens;
        // Lazy, so each branch below evaluates only its own gate. sdpa_ocl alone reads a single-element runtime mask, and
        // it needs no oneDNN microkernel support (the lane already means XMX), so it does not ask supports_micro_sdpa().
        auto dpas_supported = [&]() {
            return ocl_lane ? dpas_sdpa_enabled(params) && SDPAOpt::dpas_sdpa_op_supported(params, true) && SDPAOclGenerator::supported(params)
                            : SDPAOpt::supports_micro_sdpa(params) && micro_only_supported(params);
        };
#endif
        GPU_DEBUG_TRACE_DETAIL << "create stages for dynamic = " << params.is_dynamic() << ", sdpa_ocl lane = " << ocl_lane << "\n";
        if (params.is_dynamic()) {
            GPU_DEBUG_TRACE_DETAIL << "add stages for dynamic ...\n";
            add_stage(regular_single_token, params);
            add_stage(indirect_single_token, params);
            add_stage(regular_multi_tokens, params);
            add_stage(indirect_multi_tokens, params);
            add_stage(regular_finalization, params);
            add_stage(indirect_finalization, params);
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
            if (dpas_supported()) {
                GPU_DEBUG_TRACE_DETAIL << "add stage for micro_sdpa  dynamic ...\n";
                add_stage(dpas_multi_tokens, params);
                add_stage(dpas_single_token, params);
            }
#endif
            GPU_DEBUG_TRACE_DETAIL << "add stage for dynamic done \n";
        } else {
            auto is_indirect = params.typed_desc<scaled_dot_product_attention>()->indirect_axis != -1;
            GPU_DEBUG_TRACE_DETAIL << "add stage for non-dynamic, is_indirect = " << is_indirect << "\n";
            // The sdpa_ocl single-token kernel handles unaligned head sizes (head < d / value < dv /
            // DKS_ACTIVE guards), so on the sdpa_ocl lane we let an unaligned decode fall through to the
            // single-token branch, which stages the multi-tokens kernel only if sdpa_ocl is not added.
            // sdpa_micro and the opt single-token kernel do not support unaligned head sizes, and
            // indirect keeps its opt fallback, so both are excluded.
            const bool is_prefill = use_multi_token_stage(params);
            const bool ocl_single_token_unaligned = ocl_lane && !is_indirect;
            if (is_prefill || (unaligned_head_size(params) && !ocl_single_token_unaligned)) {
                if (is_indirect) {
                    GPU_DEBUG_TRACE_DETAIL << "add stage for indirect non-dynamic with prefill_stage \n";
                    add_stage(indirect_multi_tokens, params);
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
                } else if (is_prefill && dpas_supported()) {
                    // Prefill only: execute() never dispatches the DPAS multi-tokens stage for one query, so an
                    // unaligned decode (sdpa_micro lane) must stage regular_multi_tokens in the else branch.
                    GPU_DEBUG_TRACE_DETAIL << "add stage for micro_sdpa non-dynamic with prefill_stage \n";
                    add_stage(dpas_multi_tokens, params);
                    // Sometimes micro kernel will fail due to "Insufficient registers in requested bundle",
                    // In this case, fallback to opt kernel.
                    if (!has_stage(dpas_multi_tokens)) {
                        OPENVINO_ASSERT(!SDPAOpt::has_per_channel_compressed_kv(params), "Per-channel compressed KV requires the micro SDPA kernel");
                        GPU_DEBUG_TRACE_DETAIL << "fail to create micro kernel, fallback to regular_multi_tokens for prefill \n";
                        add_stage(regular_multi_tokens, params);
                    }
#endif
                } else {
                    GPU_DEBUG_TRACE_DETAIL << "add stage regular_multi_tokens kernels with prefill_stage \n";
                    add_stage(regular_multi_tokens, params);
                }
            } else {
                GPU_DEBUG_TRACE_DETAIL << "add stage single_tokens \n";
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
                const auto& gfx_ver = params.get_program().get_engine().get_device_info().gfx_ver;
                bool is_ARL_H = (gfx_ver.major == 12 && gfx_ver.minor == 74);
                bool can_use_micro_sdpa = dpas_supported() && !is_ARL_H && !is_indirect && single_query_row(params);
                if (can_use_micro_sdpa) {
                    add_stage(dpas_single_token, params);
                }
#endif
                if (unaligned_head_size(params) && !has_stage(ocl_single_token)) {
                    // Unaligned decode on the sdpa_ocl lane whose sdpa_ocl stage was refused or could not be added:
                    // execute() runs regular_multi_tokens, the only opt kernel that handles unaligned heads.
                    GPU_DEBUG_TRACE_DETAIL << "no sdpa_ocl single-token stage for unaligned head size, add regular_multi_tokens \n";
                    add_stage(regular_multi_tokens, params);
                } else {
                    add_stage(is_indirect ? indirect_single_token : regular_single_token, params);
                    if (get_partitions_num(params, SDPAStage::SINGLE_TOKEN) > 1) {
                        add_stage(is_indirect ? indirect_finalization : regular_finalization, params);
                    }
                }
            }
        }
    }

#ifdef ENABLE_ONEDNN_FOR_GPU
    // sdpa_micro limits on top of SDPAOpt::supports_micro_sdpa(), which the sdpa_ocl lane and validate_impl share.
    static bool micro_only_supported(const RuntimeParams& params) {
        // sdpa_micro.cl loads Q as packed halves and stores half output, so f32 would be read wrong. Its codegen
        // happens to reject f32 today ("No matching kernel", swallowed by add_stage), which is not a guarantee.
        const auto is_16bit = [](const ov::element::Type& dt) {
            return dt == ov::element::f16 || dt == ov::element::bf16;
        };
        if (!is_16bit(params.get_input_layout(0).data_type) || !is_16bit(params.get_output_layout(0).data_type) ||
            params.get_input_layout(1).data_type == ov::element::f32 || params.get_input_layout(2).data_type == ov::element::f32) {
            return false;
        }
        // WA: Disable micro SDPA on xe3p for head_size <= 64 due to oneDNN micro-kernel
        // accuracy issues (produces inf/nan) after oneDNN main branch integration.
        if (params.get_device_info().arch == gpu_arch::xe3p) {
            const auto desc = params.typed_desc<scaled_dot_product_attention>();
            const auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
            if (get_head_size(params.get_input_layout(1), extended_input_k_transpose_order) <= 64) {
                return false;
            }
        }
        return true;
    }
#endif

    [[nodiscard]] event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        const auto& params = *instance.get_impl_params();
        auto new_params = SDPABase::requires_shape_canonicalization(params) ? SDPABase::static_canonicalize_shapes(params) : params;
        const bool multi_token_rows = use_multi_token_stage(new_params);
        bool is_indirect = need_indirect_load(static_cast<scaled_dot_product_attention_inst&>(instance));
        GPU_DEBUG_TRACE_DETAIL << "execute indirect = " << is_indirect << ", multi_token_rows = " << multi_token_rows << "\n";
        update_rt_params(instance);

        kernel_dump_info.clear_entries();

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        const auto k_dt = new_params.input_layouts[1].data_type;
        const bool is_kv_compressed = data_type_traits::is_i8_u8(k_dt) || data_type_traits::is_i4_u4(k_dt);
        const auto kv_cache_dt = new_params.get_program().get_config().get_kv_cache_precision();
        const bool is_int4_kv = is_kv_compressed && ov::element::Type(kv_cache_dt).bitwidth() == 4;
        const bool is_per_channel_kv = SDPAOpt::has_per_channel_compressed_kv(new_params);

        // At most one lane's pair is staged, so the order of the two checks below does not matter.
        if (multi_token_rows && !is_indirect && (!is_int4_kv || is_per_channel_kv)) {
            if (has_stage(ocl_multi_tokens)) {
                GPU_DEBUG_TRACE_DETAIL << "execute ocl_multi_tokens for prefill \n";
                return execute_stage(events, instance, ocl_multi_tokens);
            }
            if (has_stage(micro_multi_tokens)) {
                GPU_DEBUG_TRACE_DETAIL << "execute micro_multi_tokens for prefill \n";
                return execute_stage(events, instance, micro_multi_tokens);
            }
        }
#endif
        // TODO: Unaligned head size is currently supported by only multi tokens kernel.
        // So far this case was observed only from the non-lm models such as vision embedding model.
        // If we need to optimize unaligned head size SDPA for 2nd+ token phase of LM model,
        // we'll need to fix single_token kernel to support unaligned head size.
        // The sdpa_ocl single-token kernel does support unaligned head sizes (head < d / value < dv /
        // DKS_ACTIVE guards). When it is staged (sdpa_ocl lane, non-indirect decode) it is used instead;
        // when it is not, the ctor stages regular_multi_tokens for a static non-indirect unaligned decode.
        if (multi_token_rows || (unaligned_head_size(new_params) && (is_indirect || !has_stage(ocl_single_token)))) {
            GPU_DEBUG_TRACE_DETAIL << "execute multi_tokens for prefill with indirect = " << is_indirect << "\n";
            return execute_stage(events, instance, is_indirect ? indirect_multi_tokens : regular_multi_tokens);
        }
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        if (!is_indirect && !is_int4_kv && single_query_row(new_params)) {
            if (has_stage(ocl_single_token)) {
                return execute_stage(events, instance, ocl_single_token);
            }
            if (has_stage(micro_single_token)) {
                return execute_stage(events, instance, micro_single_token);
            }
        }
#endif
        const auto num_of_partitions = get_partitions_num(new_params, SDPAStage::SINGLE_TOKEN);
        GPU_DEBUG_TRACE_DETAIL << "execute single_tokens with indirect = " << is_indirect << "\n";
        auto ev = execute_stage(events, instance, is_indirect ? indirect_single_token : regular_single_token);
        if (num_of_partitions > 1) {
            GPU_DEBUG_TRACE_DETAIL << "execute single_tokens_finalization (" << num_of_partitions << ") with indirect = " << is_indirect << "\n";
            ev = execute_stage({ev}, instance, is_indirect ? indirect_finalization : regular_finalization);
        }
        return ev;
    }

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        std::vector<BufferDescriptor> internal_buffers;
        auto params_canonicalization = SDPABase::requires_shape_canonicalization(params) ? SDPABase::static_canonicalize_shapes(params) : params;
        // exp_sums and max_logits hold one value per output row and partition; the output is V_HEAD_SIZE wide
        const auto v_head_size = SDPABase::get_effective_v_head_size(params_canonicalization);

        const auto num_of_partitions = get_partitions_num(params_canonicalization, SDPAStage::SINGLE_TOKEN);
        const auto multi_token_rows = use_multi_token_stage(params_canonicalization);
        const size_t buf_elements_count = (num_of_partitions == 1 || multi_token_rows) ? 1 : params.output_layouts[0].count() / v_head_size * num_of_partitions;
        const size_t tmp_out_elements_count = (num_of_partitions == 1 || multi_token_rows) ? 2 : params.output_layouts[0].count() * num_of_partitions;

        internal_buffers.emplace_back(buf_elements_count, ov::element::f32);
        internal_buffers.emplace_back(buf_elements_count, ov::element::f32);
        internal_buffers.emplace_back(tmp_out_elements_count, params.output_layouts[0].data_type);

        return internal_buffers;
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<SDPAOptImpl>(this);
    }
};

bool SDPAOpt::has_bf16_compressed_kv_zero_point(const kernel_impl_params& params) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    if (!desc->is_kv_compressed || desc->quantization_attributes.quantization_type != ov::op::internal::DynamicQuantize::QuantizationType::Asymmetric ||
        desc->quantization_attributes.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar) {
        return false;
    }

    const auto& k_layout = params.get_input_layout(1);
    if (!data_type_traits::is_i8_u8(k_layout.data_type) && !data_type_traits::is_i4_u4(k_layout.data_type)) {
        return false;
    }

    // Per-channel compressed KV is only supported by the micro kernel, so it cannot be taken over by the
    // regular stages and is not supposed to match here.
    if (has_per_channel_compressed_kv(params)) {
        return false;
    }

    const auto data_inputs_num = get_data_inputs_num(*desc);
    return params.get_input_layout(data_inputs_num + 2).data_type == ov::element::bf16;
#else
    UNUSED(params);
    return false;
#endif
}

bool SDPAOpt::supports_micro_sdpa(const RuntimeParams& params) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    if (!dpas_sdpa_enabled(params)) {
        return false;
    }

    auto& engine = params.get_program().get_engine();
    const auto& device_info = engine.get_device_info();

    if (device_info.supports_immad) {
        const auto supports_microkernels = cldnn::query_microkernels_supported(engine, params.get_program().get_config());
        if (device_info.arch < gpu_arch::xe_hpg || !supports_microkernels) {
            return false;
        }
    } else {
        return false;
    }

    return dpas_sdpa_op_supported(params, false);
#else
    UNUSED(params);
    return false;
#endif
}

bool SDPAOpt::dpas_sdpa_op_supported(const RuntimeParams& params, bool allow_scalar_mask) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    auto desc = params.typed_desc<scaled_dot_product_attention>();

    const auto& q_layout = params.get_input_layout(0);
    const auto& k_layout = params.get_input_layout(1);
    const auto& v_layout = params.get_input_layout(2);

    // Will check it later to decide whether support micro kernel
    // if (desc->indirect_axis != -1) {
    //     // Micro kernel does not support indirect axis
    //     return false;
    // }

    auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
    auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
    auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);

    ov::Dimension Q_num_heads_dim = get_num_heads(q_layout, extended_input_q_transpose_order);
    ov::Dimension K_num_heads_dim = get_num_heads(k_layout, extended_input_k_transpose_order);
    ov::Dimension V_num_heads_dim = get_num_heads(v_layout, extended_input_v_transpose_order);

    // Sub-byte INT4 V packed along the outer head_size dim ([B, H, head_size/2, seq_kv]) has no matching gemmstone MatrixLayout.
    const bool is_v_transposed = extended_input_v_transpose_order[2] == 3 && extended_input_v_transpose_order[3] == 2;
    const bool is_int4_kv = desc->is_kv_compressed && scaled_dot_product_attention_inst::is_int4_kv_cache(params);
    const bool supported_v_order = extended_input_v_transpose_order[3] == 3 || (is_v_transposed && !is_int4_kv);
    if (extended_input_q_transpose_order[3] != 3 || extended_input_k_transpose_order[3] != 3 || !supported_v_order) {
        return false;
    }

    if (Q_num_heads_dim.is_dynamic() || K_num_heads_dim.is_dynamic() || V_num_heads_dim.is_dynamic() || K_num_heads_dim != V_num_heads_dim) {
        return false;
    }

    auto K_head_size = get_head_size(k_layout, extended_input_k_transpose_order);
    auto V_head_size = get_head_size(v_layout, extended_input_v_transpose_order);
    if (K_head_size != V_head_size || K_head_size > 512 || V_head_size > 512) {
        return false;
    }

    auto data_inputs_num = get_data_inputs_num(*desc);
    // A single-element runtime attention mask (rank-0 scalar or 1-element 1D placeholder) is
    // supported only by the sdpa_ocl kernel, which reads the one value and adds it to every logit.
    // sdpa_micro does not support it, so it is rejected unless the caller (ocl path) allows it.
    const auto mask_idx = 3LU;
    if (!desc->attn_mask_val.has_value() && data_inputs_num > mask_idx && !params.get_input_layout(mask_idx).is_dynamic() &&
        params.get_input_layout(mask_idx).count() == 1 && !allow_scalar_mask) {
        return false;
    }
    if (q_layout.get_partial_shape()[mask_idx].get_length() > 512) {
        return false;
    }

    // Known limitation: In vision encoding model of qwen-vl, when the shape of sdpa is 3D and num_heads is 1,
    // there is an accuracy issue with sdpa_micro kernel. Therefore, it is currently restricted to execute with sdpa_opt kernel.
    const bool is_output_rank_4d = desc->output_transpose_order.size() == 4;

    // Asymmetric compressed KV with a bf16 zero-point buffer must not use the oneDNN micro SDPA stage:
    // It emits NaN output and oneDNN own tests haven't test this combination yet
    if (has_bf16_compressed_kv_zero_point(params)) {
        return false;
    }

    return is_output_rank_4d;
#else
    UNUSED(params);
    UNUSED(allow_scalar_mask);
    return false;
#endif
}

std::unique_ptr<primitive_impl> SDPAOpt::create_impl(const program_node& node, const RuntimeParams& params) const {
    assert(node.is_type<scaled_dot_product_attention>());
    try {
        return std::make_unique<SDPAOptImpl>(params);
    } catch (const std::exception& e) {
        OPENVINO_THROW("Failed to create SDPAOptImpl: ", e.what());
    }
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::scaled_dot_product_attention)
BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::SDPAOptImpl)
