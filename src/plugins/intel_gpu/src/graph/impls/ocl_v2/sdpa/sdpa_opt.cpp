// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

// clang-format off
// Put this file at first to avoid incorrect header files includes order.
// For example, intel_gpu/runtime/utils.hpp will causes compiling error in hash<dnnl::impl::primitive_hashing::key_t>
#include "sdpa_gen_ocl.hpp"
#include "sdpa_gen_ocl_decode.hpp"
// clang-format on

#include "sdpa_opt.hpp"

#include <algorithm>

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
// while its loads and the output reduction use the V width. A transposed V is read by the sdpa_ocl multi-token stage
// (or the one-row opt stage), never by the key-partitioned stage for several rows.
bool single_token_supports_query_rows(const RuntimeParams& params) {
    return !SDPAOpt::has_per_channel_compressed_kv(params) && !SDPABase::has_transposed_v(params) &&
           !params.typed_desc<scaled_dot_product_attention>()->has_sink_input &&
           get_partitions_num(params, SDPAStage::SINGLE_TOKEN) <= get_max_partitions_num() &&
           SDPABase::get_effective_v_head_size(params) <= SDPABase::get_effective_k_head_size(params);
}

bool single_token_partitions_overflow(const RuntimeParams& params) {
    return !params.is_dynamic() && get_partitions_num(params, SDPAStage::SINGLE_TOKEN) > get_max_partitions_num();
}

bool use_multi_token_stage(const RuntimeParams& params) {
    const auto query_rows = get_target_seq_len(params);
    return query_rows > max_single_token_rows || (query_rows > 1 && !single_token_supports_query_rows(params));
}

// Micro single-token kernel has no key partitions, so it is used for one query row only.
bool single_query_row(const RuntimeParams& params) {
    return get_target_seq_len(params) <= 1;
}

}  // namespace

bool SDPAOpt::has_per_channel_compressed_kv(const kernel_impl_params& params) {
    return SDPABase::has_per_channel_compressed_kv(params);
}

bool SDPAOpt::per_channel_kv_on_dpas_lane(const kernel_impl_params& params) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    return sdpa_ocl_serves_op(params, false);
#else
    (void)params;
    return false;
#endif
}

bool SDPAOpt::transposed_v_on_dpas_lane(const kernel_impl_params& params) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    return SDPABase::transposed_v_reader_ok(params) && sdpa_ocl_serves_op(params, false);
#else
    (void)params;
    return false;
#endif
}

namespace {
// unaligned_head_size() of the head sizes the kernels see: a packed 4-bit per-channel cache holds two channels per byte
// (SDPABase::get_effective_k_head_size()). Every other op keeps the layouts' sizes.
bool unaligned_kv_head(const RuntimeParams& params) {
    if (!SDPABase::has_per_channel_compressed_kv(params) || !SDPABase::is_int4_kv_cache(params)) {
        return unaligned_head_size(params);
    }
    return SDPABase::get_effective_k_head_size(params) % 16 != 0 || SDPABase::get_effective_v_head_size(params) % 16 != 0;
}

// Several query rows of an unaligned head go to the multi-token stages: the key-partitioned single-token stage (use_multi_token_stage())
// does not support unaligned heads, and the sdpa_ocl single-token stage takes one row only.
bool use_multi_token_rows(const RuntimeParams& params) {
    return use_multi_token_stage(params) || (get_target_seq_len(params) > 1 && unaligned_kv_head(params));
}

// Whether the opt stages take this plain SDPA op: the head sizes with which the op stays fused on an XMX device off the
// sdpa_ocl lane (transformations_pipeline.cpp), 64 to 512 and even, and a head size that is not a multiple of 16 only
// with f16 / bf16 K and V. On the lane the op stays fused at every head size up to 256, so on xe_hpg (below) an op
// outside these keeps sdpa_ocl.
bool opt_stages_take_head(const RuntimeParams& params) {
    const auto desc = params.typed_desc<scaled_dot_product_attention>();
    const auto& k_layout = params.get_input_layout(1);
    const auto& v_layout = params.get_input_layout(2);
    // A packed 4-bit per-channel cache: the unpacked head sizes (unaligned_kv_head()).
    const bool pc_int4 = SDPABase::has_per_channel_compressed_kv(params) && SDPABase::is_int4_kv_cache(params);
    const auto k_head_size = pc_int4 ? SDPABase::get_effective_k_head_size(params) : get_head_size(k_layout, desc->input_k_transpose_order);
    const auto v_head_size = pc_int4 ? SDPABase::get_effective_v_head_size(params) : get_head_size(v_layout, desc->input_v_transpose_order);
    const auto max_head = std::min<int64_t>(static_cast<int64_t>(params.get_device_info().max_work_group_size), 512);
    for (const auto head : {k_head_size, v_head_size}) {
        if (head < 64 || head > max_head || head % 2 != 0) {
            return false;
        }
    }
    const bool f16_kv = ov::element::Type(k_layout.data_type).size() >= 2 && ov::element::Type(v_layout.data_type).size() >= 2;
    return f16_kv || !unaligned_kv_head(params);
}

bool opt_rows_4byte_aligned(const RuntimeParams& canonical_params, int64_t k_head_size, int64_t v_head_size) {
    const auto row_4byte_aligned = [](int64_t width, const ov::element::Type& dt) {
        return dt.bitwidth() < 8 || (static_cast<size_t>(width) * dt.size()) % 4 == 0;
    };
    const bool k_aligned = row_4byte_aligned(k_head_size, canonical_params.get_input_layout(0).data_type) &&
                           row_4byte_aligned(k_head_size, canonical_params.get_input_layout(1).data_type);
    const bool v_aligned = row_4byte_aligned(v_head_size, canonical_params.get_input_layout(2).data_type) &&
                           row_4byte_aligned(v_head_size, canonical_params.get_output_layout(0).data_type);
    return k_aligned && v_aligned;
}

bool opt_single_token_resources_supported(const RuntimeParams& canonical_params) {
    const auto k_head_size = SDPABase::get_effective_k_head_size(canonical_params);
    const auto v_head_size = SDPABase::get_effective_v_head_size(canonical_params);
    if (k_head_size <= 0 || v_head_size <= 0 || !opt_rows_4byte_aligned(canonical_params, k_head_size, v_head_size)) {
        return false;
    }
    const auto& info = canonical_params.get_device_info();
    constexpr size_t subgroup_size = 16;
    const size_t v_head_u = static_cast<size_t>(v_head_size);
    const size_t sg_scale = get_sg_number_scale_factor(info, v_head_u, SDPAStage::SINGLE_TOKEN);
    const size_t wg_size = v_head_u * sg_scale;
    const size_t fin_wg_size = align_to(v_head_u, subgroup_size);
    if (info.max_work_group_size > 0 && (wg_size > info.max_work_group_size || fin_wg_size > info.max_work_group_size)) {
        return false;
    }
    if (info.max_local_mem_size > 0) {
        const size_t q_elem_bytes = canonical_params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4;
        const size_t partition_size = get_seq_len_partition_size(info, v_head_u, SDPAStage::SINGLE_TOKEN);
        const size_t subgroups_per_wg = ceil_div(wg_size, subgroup_size);
        // Single-token SLM: query_local[K_HEAD_SIZE], qk_local[SEQ_LEN_PARTITION_SIZE], qk_max_vals[SUBGROUPS_PER_WG], qk_sum_vals[SUBGROUPS_PER_WG].
        const size_t slm_bytes = static_cast<size_t>(k_head_size) * q_elem_bytes + (partition_size + 2 * subgroups_per_wg) * sizeof(float);
        if (slm_bytes > info.max_local_mem_size) {
            return false;
        }
        // Finalization stage SLM (used when dynamic or when single-token spawns >1 key partition).
        if (canonical_params.is_dynamic() || get_partitions_num(canonical_params, SDPAStage::SINGLE_TOKEN) > 1) {
            const size_t fin_subgroups = ceil_div(v_head_u, subgroup_size);
            const size_t fin_slm_bytes = (fin_subgroups + get_max_partitions_num()) * sizeof(float);
            if (fin_slm_bytes > info.max_local_mem_size) {
                return false;
            }
        }
    }
    return true;
}

bool opt_multi_token_resources_supported(const RuntimeParams& canonical_params) {
    const auto k_head_size = SDPABase::get_effective_k_head_size(canonical_params);
    const auto v_head_size = SDPABase::get_effective_v_head_size(canonical_params);
    if (k_head_size <= 0 || v_head_size <= 0 || !opt_rows_4byte_aligned(canonical_params, k_head_size, v_head_size)) {
        return false;
    }
    const auto& info = canonical_params.get_device_info();
    constexpr size_t subgroup_size = 16;
    constexpr size_t target_seq_block = 16;
    const size_t v_head_u = static_cast<size_t>(v_head_size);
    const size_t sg_scale = get_sg_number_scale_factor(info, v_head_u, SDPAStage::MULTI_TOKENS);
    const size_t wg_size = align_to(v_head_u * sg_scale, subgroup_size);
    if (info.max_work_group_size > 0 && wg_size > info.max_work_group_size) {
        return false;
    }
    // Verify multi-token SLM footprint fits the device local memory budget; oversized shapes (e.g. f32 MLA
    // K=576/V=512 on 64 KB SLM) fall back to sdpa_ref rather than failing OpenCL compilation/enqueue.
    if (info.max_local_mem_size > 0) {
        const size_t q_elem_bytes = canonical_params.get_input_layout(0).data_type == ov::element::f16 ? 2 : 4;
        const size_t out_elem_bytes = canonical_params.get_output_layout(0).data_type == ov::element::f16 ? 2 : 4;
        const size_t partition_size = get_seq_len_partition_size(info, v_head_u, SDPAStage::MULTI_TOKENS);
        const size_t subgroups_per_wg = ceil_div(v_head_u * sg_scale, subgroup_size);
        const bool flashattn_v2 = canonical_params.prog != nullptr && canonical_params.get_program().get_config().get_could_use_flashattn_v2();
        const size_t softmax_sg_arrays = flashattn_v2 ? 1 : 2;
        const size_t softmax_q_arrays = flashattn_v2 ? 3 : 4;
        const size_t slm_query_bytes = static_cast<size_t>(k_head_size) * target_seq_block * q_elem_bytes;
        const size_t slm_qk_bytes = std::max(target_seq_block * partition_size * out_elem_bytes,
                                             sg_scale > 1 ? target_seq_block * (sg_scale - 1) * v_head_u * sizeof(float) : size_t{0});
        const size_t slm_softmax_bytes = (softmax_sg_arrays * target_seq_block * subgroups_per_wg + softmax_q_arrays * target_seq_block) * sizeof(float);
        if (slm_query_bytes + slm_qk_bytes + slm_softmax_bytes > info.max_local_mem_size) {
            return false;
        }
    }
    return true;
}
}  // namespace

#ifdef ENABLE_ONEDNN_FOR_GPU
namespace {
// Knob (OV_GPU_ENABLE_SDPA_MICRO=0, a historical name): the DPAS SDPA kernel (sdpa_ocl) off, so the op runs the OCL
// sdpa_opt kernels, for accuracy A/B without rebuilding.
bool dpas_sdpa_enabled(const RuntimeParams& params) {
    if (!params.get_program().get_config().get_enable_sdpa_micro()) {
        GPU_DEBUG_TRACE_DETAIL << "[GPU] DPAS SDPA kernel (sdpa_ocl) DISABLED via OV_GPU_ENABLE_SDPA_MICRO=0; "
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

    // Off as it was with the removed micro stage; replay of the remaining stages has not been checked.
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

    // The DPAS kernel (sdpa_ocl). Its stages exist in every impl, because a loaded or cloned impl is default-constructed
    // and only gets _order (indices into _stages) back; the params ctor adds them where sdpa_ocl serves the op and
    // everything after that reads has_stage(), never the environment. Indices 6/7, and 8 for the finalization of the
    // single-token stage's key partitions (SDPAOclGenerator::uses_decode_split()).
    // Created only with oneDNN; has_stage() of a null stage is false.
    Stage::Ptr ocl_single_token;
    Stage::Ptr ocl_multi_tokens;
    Stage::Ptr ocl_finalization;

    SDPAOptImpl() : SDPAImplBase(SDPAOpt::get_type_info_static()) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        ocl_single_token = make_stage<SDPAOclGenerator>(!prefill);
        ocl_multi_tokens = make_stage<SDPAOclGenerator>(prefill);
        ocl_finalization = make_stage<SDPAOptGeneratorFinalization>(!indirect, true);
#endif
    }
    explicit SDPAOptImpl(const RuntimeParams& impl_param) : SDPAOptImpl() {
        auto params = SDPABase::requires_shape_canonicalization(impl_param) ? SDPABase::static_canonicalize_shapes(impl_param) : impl_param;
        // sdpa_ocl on the lane sdpa_ocl_selected() picks (xe_hpc, Xe2+ and xe_hpg XMX; the table in docs/sdpa_ocl.md). Where it
        // is refused, and on every other device, the opt kernels run.
        const bool ocl_lane = cldnn::paged_attention::sdpa_ocl_selected(params.get_device_info());
#ifdef ENABLE_ONEDNN_FOR_GPU
        // Lazy, so only the branches below that need it evaluate the gate. sdpa_ocl reads a single-element runtime mask
        // too, and it needs no oneDNN microkernel support (the lane already means XMX).
        auto dpas_supported = [&]() {
            return SDPAOpt::sdpa_ocl_serves_op(params, true);
        };
        // xe_hpg runs a one-query step (decode) of plain SDPA on the opt stages ("Where it runs" in the docs). PREFILL keeps
        // sdpa_ocl on every arch, and so does a decode the opt stages do not take (opt_stages_take_head()), or one with a
        // transposed V they cannot read (only the single-token stage reads it, and not at a head that is not a multiple of
        // 16), which skips the ARL-H rule below too.
        const bool tv_needs_ocl_single_token =
            SDPABase::has_transposed_v(params) && (!SDPABase::opt_single_token_reads_transposed_v(params) || !opt_stages_take_head(params) ||
                                                   unaligned_kv_head(params) || single_token_partitions_overflow(params));
        // Per-channel compressed KV likewise: the opt stages read one scale per token, but for the single-token stage on
        // xe_hpg (KV_COMP_PER_CHANNEL), at the heads it takes and within MAX_PARTITIONS_NUM partitions.
        const bool pc_needs_ocl_single_token =
            SDPABase::has_per_channel_compressed_kv(params) && (!SDPABase::opt_single_token_reads_per_channel(params) || !opt_stages_take_head(params) ||
                                                                unaligned_kv_head(params) || single_token_partitions_overflow(params));
        const bool needs_ocl_single_token = tv_needs_ocl_single_token || pc_needs_ocl_single_token;
        const bool ocl_single_token_ok = params.get_device_info().arch != gpu_arch::xe_hpg || !opt_stages_take_head(params) || needs_ocl_single_token;
#endif
        GPU_DEBUG_TRACE_DETAIL << "create stages for dynamic = " << params.is_dynamic() << ", sdpa_ocl lane = " << ocl_lane << "\n";
        if (params.is_dynamic()) {
            GPU_DEBUG_TRACE_DETAIL << "add stages for dynamic ...\n";
            if (!unaligned_kv_head(params) && opt_single_token_resources_supported(params)) {
                add_stage(regular_single_token, params);
                add_stage(indirect_single_token, params);
                add_stage(regular_finalization, params);
                add_stage(indirect_finalization, params);
            }
            if (opt_multi_token_resources_supported(params)) {
                add_stage(regular_multi_tokens, params);
                add_stage(indirect_multi_tokens, params);
            }
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
            if (dpas_supported()) {
                GPU_DEBUG_TRACE_DETAIL << "add stage for sdpa_ocl dynamic ...\n";
                add_stage(ocl_multi_tokens, params);
                // A rank-3 op keeps the opt single-token kernel for one query ("Rank-3 plain SDPA" in the docs).
                if (ocl_single_token_ok && params.typed_desc<scaled_dot_product_attention>()->input_q_transpose_order.size() != 3) {
                    add_stage(ocl_single_token, params);
                    if (has_stage(ocl_single_token) && SDPAOclGenerator::uses_decode_split(params)) {
                        add_stage(ocl_finalization, params);
                    }
                }
            }
#endif
            GPU_DEBUG_TRACE_DETAIL << "add stage for dynamic done \n";
        } else {
            auto is_indirect = params.typed_desc<scaled_dot_product_attention>()->indirect_axis != -1;
            GPU_DEBUG_TRACE_DETAIL << "add stage for non-dynamic, is_indirect = " << is_indirect << "\n";
            // The sdpa_ocl single-token kernel handles unaligned head sizes (head < d / value < dv /
            // DKS_ACTIVE guards), so on the sdpa_ocl lane we let an unaligned decode fall through to the
            // single-token branch, which stages the multi-tokens kernel only if sdpa_ocl is not added.
            // The opt single-token kernel does not support unaligned head sizes, and indirect keeps
            // its opt fallback, so both are excluded.
            const bool is_prefill = use_multi_token_rows(params);
#ifdef ENABLE_ONEDNN_FOR_GPU
            const bool ocl_single_token_unaligned = ocl_lane && !is_indirect && ocl_single_token_ok;
#else
            const bool ocl_single_token_unaligned = ocl_lane && !is_indirect;
#endif
            if (is_prefill || (unaligned_kv_head(params) && !ocl_single_token_unaligned)) {
                if (is_indirect) {
                    GPU_DEBUG_TRACE_DETAIL << "add stage for indirect non-dynamic with prefill_stage \n";
                    add_stage(indirect_multi_tokens, params);
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
                } else if (is_prefill && dpas_supported()) {
                    // Prefill only: execute() never dispatches the DPAS multi-tokens stage for one query.
                    GPU_DEBUG_TRACE_DETAIL << "add stage for sdpa_ocl non-dynamic with prefill_stage \n";
                    add_stage(ocl_multi_tokens, params);
                    // add_stage() swallows a codegen failure; fall back to the opt kernel then if its resources fit.
                    if (!has_stage(ocl_multi_tokens) && opt_multi_token_resources_supported(params)) {
                        GPU_DEBUG_TRACE_DETAIL << "fail to create sdpa_ocl kernel, fallback to regular_multi_tokens for prefill \n";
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
                const bool use_sdpa_ocl = ocl_single_token_ok && dpas_supported() &&
                                          (cldnn::paged_attention::sdpa_ocl_plain_single_token_ok(params.get_device_info()) || needs_ocl_single_token) &&
                                          !is_indirect && single_query_row(params);
                if (use_sdpa_ocl) {
                    add_stage(ocl_single_token, params);
                    if (has_stage(ocl_single_token) && SDPAOclGenerator::decode_partitions(params) > 1) {
                        add_stage(ocl_finalization, params);
                    }
                }
                if (SDPABase::has_per_channel_compressed_kv(params) && single_token_partitions_overflow(params) && !has_stage(ocl_single_token) &&
                    dpas_supported()) {
                    add_stage(ocl_multi_tokens, params);
                }
#endif
                const bool int4_kv = SDPABase::is_int4_kv_cache(params);
                const bool ocl_single_usable = has_stage(ocl_single_token) && !is_indirect && !int4_kv;
                const bool overflow_to_multi = SDPAOpt::opt_single_token_overflow_uses_multi_token(params);
                if ((unaligned_kv_head(params) || overflow_to_multi) && !ocl_single_usable) {
                    // Unaligned decode or supported >MAX_PARTITIONS_NUM decode without an sdpa_ocl single-token stage:
                    // execute() runs multi_tokens, which handles unaligned heads and streams arbitrary key lengths.
                    GPU_DEBUG_TRACE_DETAIL << "no usable sdpa_ocl single-token stage for unaligned head or partition overflow, add multi_tokens \n";
                    add_stage(is_indirect ? indirect_multi_tokens : regular_multi_tokens, params);
                } else if (!ocl_single_usable) {
                    add_stage(is_indirect ? indirect_single_token : regular_single_token, params);
                    if (get_partitions_num(params, SDPAStage::SINGLE_TOKEN) > 1) {
                        add_stage(is_indirect ? indirect_finalization : regular_finalization, params);
                    }
                }
            }
        }
    }

    [[nodiscard]] event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        const auto& params = *instance.get_impl_params();
        auto new_params = SDPABase::requires_shape_canonicalization(params) ? SDPABase::static_canonicalize_shapes(params) : params;
        const bool multi_token_rows = use_multi_token_rows(new_params);
        bool is_indirect = need_indirect_load(static_cast<scaled_dot_product_attention_inst&>(instance));
        GPU_DEBUG_TRACE_DETAIL << "execute indirect = " << is_indirect << ", multi_token_rows = " << multi_token_rows << "\n";
        update_rt_params(instance);

        kernel_dump_info.clear_entries();

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        const auto k_dt = new_params.input_layouts[1].data_type;
        const bool is_kv_compressed = data_type_traits::is_i8_u8(k_dt) || data_type_traits::is_i4_u4(k_dt);
        const auto kv_cache_dt = new_params.get_program().get_config().get_kv_cache_precision();
        const bool is_int4_kv = is_kv_compressed && ov::element::Type(kv_cache_dt).bitwidth() == 4;

        // Per-channel compressed KV is read by sdpa_ocl (validate_impl() admits it where sdpa_ocl serves it) and on xe_hpg by
        // the opt single-token stage (KV_COMP_PER_CHANNEL), which the ctor leaves its one-query steps to where it takes the
        // head; every other opt stage reads one scale per token, so a missing stage must fail here rather than give wrong
        // output. A plain int4 cache otherwise stays on the opt kernels (sdpa_ocl unpacks the nibbles of the per-channel one only).
        const bool per_channel_kv = SDPABase::has_per_channel_compressed_kv(new_params);
        if (per_channel_kv) {
            const bool overflow = single_token_partitions_overflow(new_params);
            const bool opt_decode = !multi_token_rows && !overflow && !has_stage(ocl_single_token) &&
                                    SDPABase::opt_single_token_reads_per_channel(new_params) && !unaligned_kv_head(new_params);
            if (!opt_decode) {
                // Overflowing single-token per-channel decode (e.g. dynamic xe_hpg >32768 keys where only
                // ocl_multi_tokens is staged) must dispatch to an sdpa_ocl per-channel stage, never regular_multi_tokens.
                auto& ocl_stage = (multi_token_rows || !has_stage(ocl_single_token)) ? ocl_multi_tokens : ocl_single_token;
                OPENVINO_ASSERT(!is_indirect && has_stage(ocl_stage),
                                "[GPU] SDPA with per-channel compressed KV needs an sdpa_ocl ",
                                (&ocl_stage == &ocl_multi_tokens) ? "multi-token" : "single-token",
                                " stage (indirect = ",
                                is_indirect,
                                ")");
                return (&ocl_stage == &ocl_multi_tokens) ? execute_stage(events, instance, ocl_multi_tokens) : execute_ocl_single_token(events, instance);
            }
            OPENVINO_ASSERT(!is_indirect, "[GPU] SDPA with per-channel compressed KV has no beam-table reader");
        }
        // A transposed V: sdpa_ocl reads it where it serves the op. Without an sdpa_ocl stage the opt kernels read it as a
        // strided V (V_HEAD_STRIDED), but for the single-token stage on xe_hpg (V_TRANSPOSED_READ, no beam table), which the
        // ctor leaves its one-query steps to where it takes the head; those go on to the opt single-token path below.
        if (SDPABase::has_transposed_v(new_params)) {
            const bool overflow = single_token_partitions_overflow(new_params);
            const bool opt_decode = !multi_token_rows && !overflow && !has_stage(ocl_single_token) &&
                                    SDPABase::opt_single_token_reads_transposed_v(new_params) && !unaligned_kv_head(new_params);
            auto& ocl_stage = (multi_token_rows || !has_stage(ocl_single_token)) ? ocl_multi_tokens : ocl_single_token;
            if (!opt_decode && !is_indirect && has_stage(ocl_stage)) {
                return (&ocl_stage == &ocl_multi_tokens) ? execute_stage(events, instance, ocl_multi_tokens) : execute_ocl_single_token(events, instance);
            }
            OPENVINO_ASSERT(!opt_decode || !is_indirect, "[GPU] SDPA with a transposed V has no beam-table reader");
        }
        if (multi_token_rows && !is_indirect && !is_int4_kv && has_stage(ocl_multi_tokens)) {
            GPU_DEBUG_TRACE_DETAIL << "execute ocl_multi_tokens for prefill \n";
            return execute_stage(events, instance, ocl_multi_tokens);
        }
#endif
        // TODO: Unaligned head size is currently supported by only multi tokens kernel.
        // So far this case was observed only from the non-lm models such as vision embedding model.
        // If we need to optimize unaligned head size SDPA for 2nd+ token phase of LM model,
        // we'll need to fix single_token kernel to support unaligned head size.
        // The sdpa_ocl single-token kernel handles unaligned head sizes and arbitrary key lengths (streaming or capped
        // at <=128 GQA decode partitions). When it is not usable, route unaligned heads and multi-token-compatible
        // partition-overflowing (>128 partitions) single-token requests to multi_tokens so the 128-slot finalization
        // buffer cannot overflow.
        const bool opt_single_token_blocked = unaligned_kv_head(new_params) || SDPAOpt::opt_single_token_overflow_uses_multi_token(new_params);
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        const bool ocl_single_usable = !is_indirect && !is_int4_kv && single_query_row(new_params) && has_stage(ocl_single_token);
#else
        const bool ocl_single_usable = false;
#endif
        if (multi_token_rows || (opt_single_token_blocked && !ocl_single_usable)) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
            if (!is_indirect && !is_int4_kv && !has_stage(regular_multi_tokens) && has_stage(ocl_multi_tokens)) {
                GPU_DEBUG_TRACE_DETAIL << "execute ocl_multi_tokens for overflowing single-token decode \n";
                return execute_stage(events, instance, ocl_multi_tokens);
            }
#endif
            GPU_DEBUG_TRACE_DETAIL << "execute multi_tokens for prefill with indirect = " << is_indirect << "\n";
            return execute_stage(events, instance, is_indirect ? indirect_multi_tokens : regular_multi_tokens);
        }
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        if (ocl_single_usable) {
            return execute_ocl_single_token(events, instance);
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

#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    // The sdpa_ocl single-token stage, then the finalization of its key partitions when there is more than one (dim 0 of
    // the stage's dispatch, SDPAOclGenerator::decode_partitions()).
    event::ptr execute_ocl_single_token(const std::vector<event::ptr>& events, primitive_inst& instance) {
        auto ev = execute_stage(events, instance, ocl_single_token);
        const auto& wgs = ocl_single_token->kd.params.workGroups;
        if (wgs.global[0] > wgs.local[0]) {
            OPENVINO_ASSERT(has_stage(ocl_finalization), "[GPU] sdpa_ocl key partitions without the finalization stage");
            ev = execute_stage({ev}, instance, ocl_finalization);
        }
        return ev;
    }
#endif

    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        std::vector<BufferDescriptor> internal_buffers;
        auto params_canonicalization = SDPABase::requires_shape_canonicalization(params) ? SDPABase::static_canonicalize_shapes(params) : params;
        // exp_sums and max_logits hold one value per output row and partition; the output is V_HEAD_SIZE wide
        const auto v_head_size = SDPABase::get_effective_v_head_size(params_canonicalization);

        const auto num_of_partitions = get_partitions_num(params_canonicalization, SDPAStage::SINGLE_TOKEN);
        const auto multi_token_rows = use_multi_token_stage(params_canonicalization);
        const bool skip_opt_single_token_buffers = num_of_partitions == 1 || multi_token_rows || single_token_partitions_overflow(params_canonicalization);
        size_t buf_elements_count = skip_opt_single_token_buffers ? 1 : params.output_layouts[0].count() / v_head_size * num_of_partitions;
        size_t tmp_out_elements_count = skip_opt_single_token_buffers ? 2 : params.output_layouts[0].count() * num_of_partitions;
        ov::element::Type tmp_out_type = params.output_layouts[0].data_type;
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
        // The key partitions of the sdpa_ocl single-token stage stay f32 up to its finalization stage (TMP_OUT_F32), which
        // only exists for them. Enough bytes for them and for the opt single-token stage, which can share the buffer.
        if (!multi_token_rows && has_stage(ocl_finalization)) {
            const size_t ocl_partitions = SDPAOclGenerator::decode_partitions(params);
            if (ocl_partitions > 1) {
                buf_elements_count = std::max(buf_elements_count, params.output_layouts[0].count() / v_head_size * ocl_partitions);
                const size_t opt_bytes = tmp_out_elements_count * tmp_out_type.size();
                tmp_out_elements_count = std::max(params.output_layouts[0].count() * ocl_partitions, ceil_div(opt_bytes, sizeof(float)));
                tmp_out_type = ov::element::f32;
            }
        }
#endif

        internal_buffers.emplace_back(buf_elements_count, ov::element::f32);
        internal_buffers.emplace_back(buf_elements_count, ov::element::f32);
        internal_buffers.emplace_back(tmp_out_elements_count, tmp_out_type);

        return internal_buffers;
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<SDPAOptImpl>(this);
    }
};

bool SDPAOpt::opt_single_token_overflow_uses_multi_token(const kernel_impl_params& params) {
    const SDPACanonicalParams canonical(params);
    const auto& p = canonical.get();
    // regular_multi_tokens / indirect_multi_tokens decode KV compression scales per token, never per channel.
    return single_token_partitions_overflow(p) && !SDPABase::has_per_channel_compressed_kv(p);
}

bool SDPAOpt::opt_head_sizes_supported(const kernel_impl_params& params, bool dpas_serves) {
    // Canonicalize rank-3 ordinary SDPA layouts to 4D before indexing with extended 4D transpose orders.
    const SDPACanonicalParams canonical(params);
    const auto& canonical_params = canonical.get();
    const auto k_head_size = SDPABase::get_effective_k_head_size(canonical_params);
    const auto v_head_size = SDPABase::get_effective_v_head_size(canonical_params);
    if (k_head_size <= 0 || v_head_size <= 0) {
        return false;
    }

    const auto& info = canonical_params.get_device_info();
    const auto desc = canonical_params.typed_desc<scaled_dot_product_attention>();
    const bool is_indirect = desc->indirect_axis != -1;
    const bool dpas_can_serve = dpas_serves && !is_indirect && k_head_size == v_head_size;
    const bool unaligned = unaligned_kv_head(canonical_params);
    const bool tv_needs_ocl_single = SDPABase::has_transposed_v(canonical_params) &&
                                     (!SDPABase::opt_single_token_reads_transposed_v(canonical_params) || !opt_stages_take_head(canonical_params) ||
                                      unaligned || single_token_partitions_overflow(canonical_params));
    const bool pc_needs_ocl_single = SDPABase::has_per_channel_compressed_kv(canonical_params) &&
                                     (!SDPABase::opt_single_token_reads_per_channel(canonical_params) || !opt_stages_take_head(canonical_params) || unaligned ||
                                      single_token_partitions_overflow(canonical_params));
    const bool needs_ocl_single = tv_needs_ocl_single || pc_needs_ocl_single;
    const bool ocl_single_arch_ok = info.arch != gpu_arch::xe_hpg || !opt_stages_take_head(canonical_params) || needs_ocl_single;

    // Validate only the regular opt stages that SDPAOptImpl actually requires for this op.
    bool need_opt_single = false;
    bool need_opt_multi = false;
    if (canonical_params.is_dynamic()) {
        const bool ocl_single_staged = dpas_can_serve && ocl_single_arch_ok && desc->input_q_transpose_order.size() != 3;
        need_opt_multi = !dpas_can_serve;
        need_opt_single = !ocl_single_staged && !unaligned;
        if (!ocl_single_staged && unaligned) {
            need_opt_multi = true;
        }
    } else if (use_multi_token_rows(canonical_params)) {
        need_opt_multi = !dpas_can_serve;
    } else {
        const bool ocl_single_staged = dpas_can_serve && ocl_single_arch_ok && single_query_row(canonical_params) &&
                                       (cldnn::paged_attention::sdpa_ocl_plain_single_token_ok(info) || needs_ocl_single);
        if (!ocl_single_staged) {
            if (unaligned || opt_single_token_overflow_uses_multi_token(canonical_params)) {
                need_opt_multi = true;
            } else {
                need_opt_single = true;
            }
        }
    }

    if (need_opt_single && !opt_single_token_resources_supported(canonical_params)) {
        return false;
    }
    if (need_opt_multi && !opt_multi_token_resources_supported(canonical_params)) {
        return false;
    }
    return true;
}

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

    // Per-channel compressed KV runs on the sdpa_ocl stages only (validate_impl(), execute()), never on the regular opt ones.
    if (has_per_channel_compressed_kv(params)) {
        return false;
    }

    const auto data_inputs_num = get_data_inputs_num(*desc);
    return params.get_input_layout(data_inputs_num + 2).data_type == ov::element::bf16;
#else
    (void)params;
    return false;
#endif
}

bool SDPAOpt::dpas_lane_op_supported(const RuntimeParams& params, bool allow_scalar_mask) {
#ifdef OV_GPU_WITH_ONEDNN_MICROKERNELS
    // dpas_sdpa_op_supported() reads 4D layouts; a rank-3 op reaches here with rank-3 ones.
    const SDPACanonicalParams canonical(params);
    return cldnn::paged_attention::sdpa_ocl_selected(params.get_device_info()) && dpas_sdpa_enabled(params) &&
           dpas_sdpa_op_supported(canonical.get(), allow_scalar_mask);
#else
    (void)params;
    (void)allow_scalar_mask;
    return false;
#endif
}

bool SDPAOpt::sdpa_ocl_serves_op(const RuntimeParams& params, bool allow_scalar_mask) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    return dpas_lane_op_supported(params, allow_scalar_mask) && SDPAOclGenerator::supported(params);
#else
    (void)params;
    (void)allow_scalar_mask;
    return false;
#endif
}

bool SDPAOpt::dpas_sdpa_op_supported(const RuntimeParams& params, bool allow_scalar_mask) {
#ifdef ENABLE_ONEDNN_FOR_GPU
    auto desc = params.typed_desc<scaled_dot_product_attention>();

    const auto& q_layout = params.get_input_layout(0);
    const auto& k_layout = params.get_input_layout(1);
    const auto& v_layout = params.get_input_layout(2);

    auto extended_input_q_transpose_order = extend_order_in_num_heads_dim(desc->input_q_transpose_order);
    auto extended_input_k_transpose_order = extend_order_in_num_heads_dim(desc->input_k_transpose_order);
    auto extended_input_v_transpose_order = extend_order_in_num_heads_dim(desc->input_v_transpose_order);

    ov::Dimension Q_num_heads_dim = get_num_heads(q_layout, extended_input_q_transpose_order);
    ov::Dimension K_num_heads_dim = get_num_heads(k_layout, extended_input_k_transpose_order);
    ov::Dimension V_num_heads_dim = get_num_heads(v_layout, extended_input_v_transpose_order);

    // The head dim must stay innermost, except for a transposed V (order {..,3,2}) that sdpa_ocl's v_tile_t reads
    // (transposed_v_reader_ok()); every other V read assumes a unit head-dim stride.
    if (extended_input_q_transpose_order[3] != 3 || extended_input_k_transpose_order[3] != 3 ||
        (extended_input_v_transpose_order[3] != 3 && !SDPABase::transposed_v_reader_ok(params))) {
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

    // sdpa_ocl takes the softmax maximum over the unscaled logits, which is the maximum of the scaled ones only for a scale
    // above 0 (with a mask, its exp2 clamp then gives uniform weights). Any other constant scale runs on sdpa_opt.
    if (desc->scale_val.has_value() && !(desc->scale_val.value() > 0.0F)) {
        return false;
    }

    auto data_inputs_num = get_data_inputs_num(*desc);
    // A single-element runtime attention mask (rank-0 scalar or 1-element 1D placeholder): the sdpa_ocl kernel reads
    // the one value and adds it to every logit. Rejected unless the caller allows it (validate_impl() does not).
    const auto mask_idx = 3LU;
    if (!desc->attn_mask_val.has_value() && data_inputs_num > mask_idx && !params.get_input_layout(mask_idx).is_dynamic() &&
        params.get_input_layout(mask_idx).count() == 1 && !allow_scalar_mask) {
        return false;
    }
    if (q_layout.get_partial_shape()[mask_idx].get_length() > 512) {
        return false;
    }

    // A rank-3 op (Q/K/V [B, L, E]) takes the DPAS kernel only where sdpa_ocl_plain_3d_ok() / _head_ok() accept it; everywhere
    // else it runs on sdpa_opt ("Rank-3 plain SDPA" in the docs).
    const bool is_output_rank_4d = desc->output_transpose_order.size() == 4;

    // Asymmetric compressed KV with a bf16 zero-point buffer stays off the DPAS kernels (the removed micro stage gave NaN on it).
    if (has_bf16_compressed_kv_zero_point(params)) {
        return false;
    }

    return is_output_rank_4d ||
           (cldnn::paged_attention::sdpa_ocl_plain_3d_ok(params.get_device_info()) && cldnn::paged_attention::sdpa_ocl_plain_3d_head_ok(K_head_size));
#else
    (void)params;
    (void)allow_scalar_mask;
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
