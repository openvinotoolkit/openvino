// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>

#include "../utils/kernel_generator.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/primitives/paged_attention.hpp"
#include "intel_gpu/primitives/scaled_dot_product_attention.hpp"
// Nothing here uses it, but the files that include this header first rely on it for the oneDNN
// headers to precede intel_gpu/runtime/utils.hpp (see the note at the top of paged_attention_opt.cpp).
#include "micro_utils.hpp"
#include "ocl_v2/utils/jitter.hpp"
#include "scaled_dot_product_attention_inst.h"
#include "sdpa_base.hpp"
#include "sdpa_ocl_hpg.hpp"

using namespace cldnn;  // TODO: Remove once namespaces are aligned
namespace ov::intel_gpu::ocl {

#ifdef ENABLE_ONEDNN_FOR_GPU
class SDPAOclGenerator : public SDPABase {
public:
    explicit SDPAOclGenerator(bool prefill) : SDPABase("sdpa_ocl", prefill ? "prefill" : "mixed", false), m_is_prefill(prefill) {}

    [[nodiscard]] std::string get_build_options(const kernel_impl_params& params) const override;

    // Queries per workgroup (the KQ workgroup query tile) of the PREFILL (is_prefill) or MIXED stage. Paged attention
    // must use exactly this as the blocked_indexes_start_and_gws_mapping stride, or part of every subsequence is left
    // uncomputed.
    static size_t get_query_block_size(const kernel_impl_params& params, bool is_prefill);

    // Whether a tiling exists for this (k_head_size, v_head_size) pair: KQ is tiled by k_head_size and the
    // S*V split by v_head_size, so the two need not be equal. Decidable from the descriptor and the arch,
    // because an added stage is compiled even for parameters it is never dispatched with.
    static bool supports_head_sizes(gpu_arch arch, size_t k_head_size, size_t v_head_size);

    // Whether sdpa_ocl.cl compiles for these layouts: xe_hpc, Xe2 or later, or xe_hpg (the SG8 arms), f16/bf16 Q and output,
    // K/V matching Q or an i8/u4 cache. An added stage is compiled even when it is never dispatched, so everything else
    // must be rejected here.
    static bool supported(const kernel_impl_params& params);

    // Decode of plain SDPA in key partitions, with the query heads of a KV group as the rows of one workgroup: the
    // single-token stage then needs the sdpa_opt finalization stage whenever decode_partitions() is above 1.
    static bool uses_decode_split(const kernel_impl_params& params);
    static size_t decode_partitions(const kernel_impl_params& params);

private:
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override;

    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override;
    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override;

    bool m_is_prefill;
};

// PagedAttention PREFILL and MIXED on an f8e4m3 KV cache (sdpa_ocl_fp8.cl, docs/sdpa_ocl.md "FP8 KV cache"): all keys come
// from the cache pages and both matmuls run on e4m3 DPAS. One kernel serves both stages (PREFILL is past_len 0).
class SDPAOclFp8Generator : public KernelGenerator {
public:
    SDPAOclFp8Generator() : KernelGenerator("sdpa_ocl_fp8") {}

    // Queries per workgroup: the blocked_indexes_start_and_gws_mapping stride of both stages.
    static size_t query_block_size(const kernel_impl_params& params);

    // An added stage is compiled even when never dispatched, so everything the kernel does not implement is rejected here.
    static bool supported(const kernel_impl_params& params);

protected:
    [[nodiscard]] std::string get_build_options(const kernel_impl_params& params) const override;
    [[nodiscard]] JitConstants get_jit_constants(const kernel_impl_params& params) const override;
    [[nodiscard]] Arguments get_arguments_desc(const kernel_impl_params& params) const override;
    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override;
};
#endif
}  // namespace ov::intel_gpu::ocl