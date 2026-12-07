// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_gemv_woq_opt.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "activation_inst.h"
#include "common_utils/jitter.hpp"
#include "data_inst.h"
#include "eltwise_inst.h"
#include "fully_connected_inst.h"
#include "intel_gpu/graph/fused_primitive_desc.hpp"
#include "intel_gpu/primitives/fully_connected.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "primitive_ocl_base.hpp"
#include "registry/registry.hpp"
#include "reorder_inst.h"
#include "utils/jitter.hpp"
#include "utils/kernel_generator.hpp"

namespace ov::intel_gpu::ocl {

namespace {

using cldnn::activation;
using cldnn::activation_func;
using cldnn::data;
using cldnn::data_types;
using cldnn::device_info;
using cldnn::device_type;
using cldnn::eltwise;
using cldnn::eltwise_mode;
using cldnn::format;
using cldnn::fully_connected;
using cldnn::fully_connected_inst;
using cldnn::fully_connected_node;
using cldnn::fused_primitive_desc;
using cldnn::gpu_arch;
using cldnn::impl_types;
using cldnn::ImplementationManager;
using cldnn::kernel_impl_params;
using cldnn::layout;
using cldnn::one_of;
using cldnn::primitive_impl;
using cldnn::program_node;
using cldnn::reorder;
using cldnn::runtime_types;
using cldnn::shape_types;

enum class PostopStepKind : int {
    none = 0,
    swish = 1,
    relu = 2,
    logistic = 3,
    eltwise_sum = 4,
    eltwise_prod = 5,
};

struct ParsedEpilogue {
    PostopStepKind step0 = PostopStepKind::none;
    PostopStepKind step1 = PostopStepKind::none;
    float act_beta = 1.0f;
    bool has_other = false;
    size_t other_dep = 0;
};

int env_gemv_woq_mode() {
    static const int mode = []() {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_OPT");
        if (env == nullptr || env[0] == '\0') {
            return -1;  // default
        }
        return std::atoi(env);
    }();
    return mode;
}

std::optional<int64_t> env_gemv_woq_u4_max_n_override() {
    static const std::optional<int64_t> max_n = []() -> std::optional<int64_t> {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_U4_MAX_N");
        if (env == nullptr || env[0] == '\0') {
            return std::nullopt;
        }
        return std::atoll(env);
    }();
    return max_n;
}

int env_gemv_woq_slm_x() {
    static const int mode = []() {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_SLM_X");
        if (env == nullptr || env[0] == '\0') {
            return -1;  // default: enable only when K > 16384
        }
        return std::atoi(env);
    }();
    return mode;
}

int env_gemv_woq_slm_sz() {
    static const int mode = []() {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_SLM_SZ");
        if (env == nullptr || env[0] == '\0') {
            return -1;  // default: auto
        }
        return std::atoi(env);
    }();
    return mode;
}

int64_t env_gemv_woq_u4_max_k() {
    static const int64_t max_k = []() -> int64_t {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_U4_MAX_K");
        if (env == nullptr || env[0] == '\0') {
            return 0;  // 0 = unlimited K
        }
        return std::atoll(env);
    }();
    return max_k;
}

int env_gemv_woq_u4_u() {
    static const int u = []() {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_U4_U");
        if (env == nullptr || env[0] == '\0') {
            return 1;  // default: 1 (OV_GPU_GEMV_WOQ_U4_U=2 still available via env)
        }
        return std::atoi(env);
    }();
    return u;
}

bool env_gemv_woq_allow_swish() {
    static const bool allow = []() {
        const char* env = std::getenv("OV_GPU_GEMV_WOQ_ALLOW_SWISH");
        if (env == nullptr || env[0] == '\0') {
            return false;  // default 0: keep proven winning envelope unless explicitly enabled
        }
        return std::atoi(env) > 0;
    }();
    return allow;
}

bool is_u4_shape_allowed(int64_t N, int64_t K, bool ep_has_eltwise_prod, bool ep_has_swish = false) {
    const int64_t max_k = env_gemv_woq_u4_max_k();
    if (max_k > 0 && K > max_k) {
        return false;
    }
    if (const auto max_n = env_gemv_woq_u4_max_n_override(); max_n.has_value()) {
        return N <= *max_n;
    }
    const bool swish_allowed = ep_has_swish && env_gemv_woq_allow_swish();
    // Default compiled-in policy: allow 4-bit (u4/i4) on the proven winning SIMD32 u4 envelope
    //   N <= 16384 && (N <= 2048 || (N >= 4096 && K >= 12288) || ep_has_eltwise_prod)
    // (plus fused swish gate_proj when OV_GPU_GEMV_WOQ_ALLOW_SWISH=1),
    // while standalone medium/wide u4 outside that envelope (e.g. [3072, 8192]) and giant u4 lm_head (N > 16384) stay on oneDNN.
    return N <= 16384 && (N <= 2048 || (N >= 4096 && K >= 12288) || ep_has_eltwise_prod || swish_allowed);
}

int env_positive_or_zero(const char* name) {
    const char* env = std::getenv(name);
    if (env == nullptr || env[0] == '\0') {
        return 0;
    }
    const int v = std::atoi(env);
    return v > 0 ? v : 0;
}

bool is_forced_gemv_woq_node(const cldnn::ExecutionConfig& config, const cldnn::primitive_id& id, bool* forced_other_ocl = nullptr) {
    if (forced_other_ocl) {
        *forced_other_ocl = false;
    }
    const auto& forcing_map = config.get_force_implementations();
    const auto it = forcing_map.find(id);
    if (it == forcing_map.end()) {
        return false;
    }
    const auto& kname = it->second.kernel_name;
    if (!kname.empty()) {
        if (kname.find("gemm_gemv_woq_opt") != std::string::npos) {
            return true;
        }
        if (forced_other_ocl) {
            *forced_other_ocl = true;
        }
    }
    return false;
}

bool extract_static_nk(const layout& wei_layout, const fully_connected& prim, int64_t* out_n, int64_t* out_k) {
    if (!prim.compressed_weights || prim.hadamard_block != 0 || !prim.weights_transposed || prim.weights_rank != 2 ||
        prim.weights_layout != ov::intel_gpu::op::FcWeightsLayout::NK) {
        return false;
    }
    if (wei_layout.is_dynamic() || wei_layout.data_padding ||
        (!format::is_default_format(wei_layout.format) && wei_layout.format != format::any)) {
        return false;
    }
    const auto& ps = wei_layout.get_partial_shape();
    if (ps.rank().is_dynamic() || ps.size() < 2) {
        return false;
    }
    for (size_t i = 2; i < ps.size(); ++i) {
        if (!ps[i].is_static() || ps[i].get_length() != 1) {
            return false;
        }
    }
    const int64_t N = ps[0].get_length();
    const int64_t K = ps[1].get_length();
    if (N < 2 || K < 16) {
        return false;
    }
    const auto wdt = wei_layout.data_type;
    if (one_of(wdt, {data_types::u4, data_types::i4})) {
        if (K % 32 != 0) {
            return false;
        }
    } else if (one_of(wdt, {data_types::u8, data_types::i8})) {
        if (K % 16 != 0) {
            return false;
        }
    } else {
        return false;
    }
    *out_n = N;
    *out_k = K;
    return true;
}

bool check_decompression_param_layout(const layout& l,
                                      bool transposed,
                                      int64_t N,
                                      int64_t K,
                                      bool post_prepare_quantization,
                                      int64_t* out_groups) {
    if (l.is_dynamic() || l.data_padding) {
        return false;
    }
    const size_t cnt = l.count();
    if (cnt == 1) {
        *out_groups = 0;  // scalar
        return true;
    }
    if (cnt % static_cast<size_t>(N) != 0) {
        return false;
    }
    const int64_t G = static_cast<int64_t>(cnt / static_cast<size_t>(N));
    if (G < 1 || K % G != 0) {
        return false;
    }
    const int64_t gs = K / G;
    if (G > 1 && gs % 16 != 0) {
        return false;
    }
    if (G == 1) {
        if (!format::is_default_format(l.format) && l.format != format::any) {
            return false;
        }
        *out_groups = 1;
        return true;
    }

    // G > 1: physical layout must be [G, N].
    // When transposed == true, logical shape is [N, G] and prepare_quantization reorders it to format::fbyx.
    // Before prepare_quantization (e.g. prepare_primitive_fusing), it is still format::bfyx.
    const auto& ps = l.get_partial_shape();
    if (ps.rank().is_dynamic() || ps.size() < 2) {
        return false;
    }
    for (size_t i = 2; i < ps.size(); ++i) {
        if (!ps[i].is_static() || ps[i].get_length() != 1) {
            return false;
        }
    }
    const int64_t d0 = ps[0].get_length();
    const int64_t d1 = ps[1].get_length();
    if (transposed) {
        if (d0 != N || d1 != G) {
            return false;
        }
        if (post_prepare_quantization) {
            if (l.format != format::fbyx) {
                return false;
            }
        } else {
            if (!one_of(l.format.value, {format::fbyx, format::bfyx, format::any})) {
                return false;
            }
        }
    } else {
        if (d0 != G || d1 != N) {
            return false;
        }
        if (!one_of(l.format.value, {format::bfyx, format::any})) {
            return false;
        }
    }
    *out_groups = G;
    return true;
}

std::optional<ParsedEpilogue> parse_epilogue(const std::vector<fused_primitive_desc>& fused) {
    ParsedEpilogue ep;
    if (fused.empty()) {
        return ep;
    }
    int step_idx = 0;
    auto push_step = [&](PostopStepKind k) -> bool {
        if (step_idx == 0) {
            ep.step0 = k;
            step_idx = 1;
            return true;
        }
        if (step_idx == 1) {
            ep.step1 = k;
            step_idx = 2;
            return true;
        }
        return false;
    };

    for (size_t i = 0; i < fused.size(); ++i) {
        const auto& fd = fused[i];
        if (fd.is_type<reorder>()) {
            // Allow trailing precision-only conversion reorder (handled by output conversion).
            const auto r = fd.typed_desc<reorder>();
            if (i + 1 != fused.size() || fd.has_outer_dep() || r->truncate || r->has_surface_input() ||
                !r->subtract_per_feature.empty()) {
                return std::nullopt;
            }
            continue;
        }
        if (fd.is_type<activation>()) {
            if (fd.has_outer_dep()) {
                return std::nullopt;
            }
            const auto act = fd.typed_desc<activation>();
            if (act->additional_params_input.is_valid()) {
                return std::nullopt;
            }
            // Only one unary activation with beta parameter is stored in ParsedEpilogue.
            if (ep.step0 == PostopStepKind::swish || ep.step0 == PostopStepKind::relu || ep.step0 == PostopStepKind::logistic) {
                return std::nullopt;
            }
            if (act->activation_function == activation_func::swish) {
                ep.act_beta = act->additional_params.a;
                if (!push_step(PostopStepKind::swish)) {
                    return std::nullopt;
                }
            } else if (act->activation_function == activation_func::relu &&
                       act->additional_params.a == 0.0f && act->additional_params.b == 0.0f) {
                if (!push_step(PostopStepKind::relu)) {
                    return std::nullopt;
                }
            } else if (act->activation_function == activation_func::logistic) {
                if (!push_step(PostopStepKind::logistic)) {
                    return std::nullopt;
                }
            } else {
                return std::nullopt;
            }
            continue;
        }
        if (fd.is_type<eltwise>()) {
            if (ep.has_other || !fd.has_outer_dep() || fd.total_num_deps != 2 || fd.deps.size() != 1 || fd.outer_dep_start_idx < 0) {
                return std::nullopt;
            }
            const auto elt = fd.typed_desc<eltwise>();
            if (!elt->stride.empty()) {
                return std::nullopt;
            }
            const bool unit_coeffs = std::all_of(elt->coefficients.begin(), elt->coefficients.end(), [](float c) {
                return c == 1.0f;
            });
            if (!unit_coeffs) {
                return std::nullopt;
            }
            PostopStepKind kind = PostopStepKind::none;
            if (elt->mode == eltwise_mode::sum) {
                kind = PostopStepKind::eltwise_sum;
            } else if (elt->mode == eltwise_mode::prod) {
                kind = PostopStepKind::eltwise_prod;
            } else {
                return std::nullopt;
            }
            if (!push_step(kind)) {
                return std::nullopt;
            }
            ep.has_other = true;
            ep.other_dep = static_cast<size_t>(fd.outer_dep_start_idx);
            continue;
        }
        return std::nullopt;
    }
    return ep;
}

struct GemvWoqTile {
    size_t wgn_sg;
    size_t rows_per_sg;
    size_t ls;
    size_t k_per_slice;
};

GemvWoqTile select_tile(int64_t N_i64,
                        int64_t K_i64,
                        bool is_4bit,
                        int64_t scale_gs,
                        size_t simd_size,
                        size_t dev_max_wgs = 1024) {
    const size_t N = static_cast<size_t>(N_i64);
    const size_t K = static_cast<size_t>(K_i64);
    const size_t gs_align = scale_gs > 0 ? static_cast<size_t>(scale_gs) : 16;
    const size_t slice_unit = std::lcm(gs_align, is_4bit ? size_t{256} : size_t{128});
    const size_t effective_max_wgs = dev_max_wgs > 0 ? dev_max_wgs : size_t{1024};
    const size_t max_sgs_per_wg = std::min<size_t>((simd_size == 32) ? size_t{8} : size_t{16},
                                                   std::max<size_t>(1, effective_max_wgs / simd_size));

    size_t rows_per_sg = 1;
    size_t wgn_sg = 4;
    size_t ls = 1;

    if (!is_4bit) {
        // 8-bit (u8/i8, GEMV_SIMD = 16): zero-prologue direct L1 activation read when K <= 16384 + 2-row reuse on medium/large N.
        if (N <= 1536 && K >= 2048) {
            // e.g. v_proj_u8 [1024, 4096]: 256 WGs * 8 SGs = 2,048 SGs, 0 slm_x prologue.
            wgn_sg = 4;
            rows_per_sg = 1;
            ls = 2;
        } else if (N >= 4608 && N < 8192 && K <= 8192) {
            // e.g. qv_merged_u8 [5120, 4096], qkv_u8 [6144, 4096]:
            // 640..768 WGs * 8 SGs = 5,120..6,144 SGs for high wave utilization with 0 SLM barriers
            // when per-channel, avoiding the wave quantization cliff of rows_per_sg = 2.
            wgn_sg = 8;
            rows_per_sg = 1;
            ls = 1;
        } else if (N > 1536 && N < 14336 && K <= 8192) {
            // e.g. o_proj_u8 / q_proj_u8 [4096, 4096], qkv_u8 [9216, 3072], up_proj_u8 [12288, 4096]:
            // 0 SLM barrier, 2 rows/SG activation reuse.
            wgn_sg = 4;
            rows_per_sg = 2;
            ls = 1;
        } else if (N < 14336 && K > 8192) {
            // e.g. down_proj_u8 [4096, 14336]: 512 WGs * 8 SGs = 4,096 SGs, 2 rows/SG activation reuse.
            wgn_sg = 4;
            rows_per_sg = 2;
            ls = 2;
        } else if (N >= 14336) {
            // e.g. up_proj_u8 [14336, 4096], lm_head_u8 [128256..151936, 4096]: 2 rows/SG reuse.
            wgn_sg = 8;
            rows_per_sg = 2;
            ls = 1;
        } else {
            wgn_sg = 4;
            rows_per_sg = 1;
            ls = 1;
        }
    } else if (simd_size == 32) {
        // 4-bit (u4/i4, GEMV_SIMD = 32): 1 SG = 32 lanes (1 full 64B GRF of half/ushort), max_sgs_per_wg = 8 (LWS <= 256).
        if (N <= 1536 && K >= 2048) {
            wgn_sg = 2;
            rows_per_sg = 2;
            ls = 2;
        } else if (N < 4096 && K >= 8192) {
            wgn_sg = 2;
            rows_per_sg = 2;
            ls = 4;
        } else if (N < 4096 && K >= 2048) {
            wgn_sg = 2;
            rows_per_sg = 2;
            ls = 2;
        } else if (N >= 4096 && K >= 8192) {
            wgn_sg = 2;
            rows_per_sg = 4;
            ls = 4;
        } else if (N >= 4096 && N < 8192) {
            wgn_sg = 4;
            rows_per_sg = 2;
            ls = 1;
        } else if (N >= 8192) {
            wgn_sg = 4;
            rows_per_sg = 4;
            ls = 1;
        } else {
            wgn_sg = 2;
            rows_per_sg = 2;
            ls = 1;
        }
    } else {
        // 4-bit SIMD16 fallback (when SIMD32 is unsupported or input is bf16 / non-integer ZP).
        if (N <= 1536 && K >= 2048) {
            rows_per_sg = 2;
            wgn_sg = 4;
            ls = 4;
        } else if (N < 4096 && K >= 8192) {
            rows_per_sg = 2;
            wgn_sg = 4;
            ls = 4;
        } else if (N < 4096 && K >= 2048) {
            rows_per_sg = 2;
            wgn_sg = 4;
            ls = 2;
        } else if (N >= 4096 && K >= 8192) {
            rows_per_sg = 4;
            wgn_sg = 4;
            ls = 4;
        } else if (N >= 4096 && N < 8192 && K >= 1024) {
            rows_per_sg = 4;
            wgn_sg = 4;
            ls = 2;
        } else if (N >= 28672) {
            rows_per_sg = 4;
            wgn_sg = 8;
            ls = 1;
        } else if (N >= 8192) {
            rows_per_sg = 2;
            wgn_sg = 8;
            ls = 1;
        } else {
            rows_per_sg = 2;
            wgn_sg = 4;
            ls = 1;
        }
    }

    // If K > 16384 and K <= 32768 (32..64 KiB slm_x/WG), ensure LWS >= 256 (96+ KiB SLM budget/WG) to avoid SLM throttling.
    const size_t min_sgs_for_lws256 = std::min<size_t>(max_sgs_per_wg, (simd_size == 32) ? size_t{8} : size_t{16});
    if (env_gemv_woq_slm_x() != 0 && K > 16384 && K <= 32768 && wgn_sg * ls < min_sgs_for_lws256) {
        if (simd_size == 32) {
            if (wgn_sg <= 2) {
                wgn_sg = 2;
                ls = 4;
            } else {
                wgn_sg = 4;
                ls = 2;
            }
        } else {
            if (wgn_sg == 4) {
                ls = 4;
            } else {
                wgn_sg = 8;
                ls = 2;
            }
        }
    }

    if (const int r_env = env_positive_or_zero("OV_GPU_GEMV_WOQ_ROWS")) {
        rows_per_sg = static_cast<size_t>(std::clamp(r_env, 1, 4));
    }
    if (const int w_env = env_positive_or_zero("OV_GPU_GEMV_WOQ_WGN_SG")) {
        wgn_sg = static_cast<size_t>(std::clamp(w_env, 1, static_cast<int>(max_sgs_per_wg)));
    }
    if (const int l_env = env_positive_or_zero("OV_GPU_GEMV_WOQ_LS")) {
        ls = static_cast<size_t>(std::clamp(l_env, 1, 8));
    }

    while (ls > 1 && K < ls * slice_unit) {
        ls /= 2;
    }
    while (wgn_sg * ls > max_sgs_per_wg && wgn_sg > 1) {
        wgn_sg /= 2;
    }
    while (wgn_sg * ls > max_sgs_per_wg && ls > 1) {
        ls /= 2;
    }

    size_t k_per_slice = K;
    if (ls > 1) {
        const size_t total_units = (K + slice_unit - 1) / slice_unit;
        const size_t units_per_slice = (total_units + ls - 1) / ls;
        k_per_slice = units_per_slice * slice_unit;
    }
    return {wgn_sg, rows_per_sg, ls, k_per_slice};
}

bool should_use_fast_simd32_u4(const RuntimeParams& params, const fully_connected& desc, int64_t N) {
    const auto& wei_l = params.weights_layout.has_value() ? *params.weights_layout : params.get_input_layout(1);
    if (!one_of(wei_l.data_type, {data_types::u4, data_types::i4})) {
        return false;
    }
    const auto& in_l = params.get_input_layout(0);
    if (in_l.data_type != data_types::f16) {
        return false;
    }
    const auto& info = params.get_device_info();
    const bool supports_simd32 =
        std::find(info.supported_simd_sizes.begin(), info.supported_simd_sizes.end(), size_t{32}) != info.supported_simd_sizes.end();
    if (!supports_simd32) {
        return false;
    }
    if (const int s_env = env_positive_or_zero("OV_GPU_GEMV_WOQ_SIMD")) {
        if (s_env == 16) {
            return false;
        }
    }
    const size_t scale_dep = desc.bias.is_valid() ? 3 : 2;
    const auto& scale_l = params.get_input_layout(scale_dep);
    const int64_t scale_groups = scale_l.count() <= 1 ? 1 : static_cast<int64_t>(scale_l.count()) / N;
    if (scale_groups > 1 && scale_l.data_type != data_types::f16) {
        return false;
    }
    if (desc.decompression_zero_point_scalar.has_value()) {
        const float v = desc.decompression_zero_point_scalar.value();
        return (std::floor(v) == v) && (std::abs(v) <= 512.0f);
    }
    if (desc.decompression_zero_point.is_valid()) {
        const size_t zp_dep = scale_dep + 1;
        const auto& zp_l = params.get_input_layout(zp_dep);
        return one_of(zp_l.data_type, {data_types::u8, data_types::i8, data_types::u4, data_types::i4});
    }
    return true;
}

int fp_dt_mode(data_types dt) {
    if (dt == data_types::f16) {
        return 0;
    }
    if (dt == data_types::bf16) {
        return 1;
    }
    return 2;  // f32
}

int zp_dt_mode(data_types dt) {
    switch (dt) {
    case data_types::u8:
        return 0;
    case data_types::i8:
        return 1;
    case data_types::u4:
        return 2;
    case data_types::i4:
        return 3;
    case data_types::f16:
        return 4;
    case data_types::f32:
        return 5;
    case data_types::bf16:
        return 6;
    default:
        return -1;
    }
}

bool validate_node_common(const program_node& node, bool check_epilogue_ops) {
    assert(node.is_type<fully_connected>());
    const auto& engine = node.get_program().get_engine();
    const auto& info = engine.get_device_info();
    const auto runtime = engine.runtime_type();
    if (runtime != runtime_types::ocl && runtime != runtime_types::ze) {
        return false;
    }

    bool forced_other_ocl = false;
    const bool is_forced = is_forced_gemv_woq_node(node.get_program().get_config(), node.id(), &forced_other_ocl);
    if (forced_other_ocl) {
        return false;
    }
    if (!FullyConnectedGemvWoqOpt::is_enabled(info, is_forced)) {
        return false;
    }

    const auto& fc_node = node.as<fully_connected>();
    if (fc_node.get_dependencies().size() < 2 || !fc_node.is_valid_output_layout()) {
        return false;
    }
    const auto get_dep_layout_if_valid = [&](size_t idx) -> const layout* {
        if (idx >= fc_node.get_dependencies().size()) {
            return nullptr;
        }
        const auto [dep_ptr, port] = fc_node.get_dependency_with_port(idx);
        const size_t port_idx = static_cast<size_t>(port);
        if (dep_ptr == nullptr || !dep_ptr->is_valid_output_layout(port_idx)) {
            return nullptr;
        }
        return &std::as_const(*dep_ptr).get_output_layout(port_idx);
    };

    const auto& prim = fc_node.get_primitive();
    const auto& wei_node = fc_node.weights();
    if (!wei_node.is_constant() && !wei_node.is_type<data>()) {
        return false;
    }

    const auto* wei_layout_ptr = get_dep_layout_if_valid(1);
    if (wei_layout_ptr == nullptr) {
        return false;
    }
    const auto& wei_layout = *wei_layout_ptr;
    int64_t N = 0;
    int64_t K = 0;
    if (!extract_static_nk(wei_layout, *prim, &N, &K)) {
        return false;
    }

    const auto wei_dt = wei_layout.data_type;
    // Before post-op fusion (`!check_epilogue_ops`) or on dynamic nodes (`m_available_impls` candidate check),
    // allow the outer u4 envelope (`N <= 16384`); the exact `(N <= 2048 || (N >= 4096 && K >= 12288) || ep_has_eltwise_prod)` rule
    // is enforced once fused_desc is populated (in `support_shapes(params)` and post-fusion static `validate_impl`).
    if (!is_forced && env_gemv_woq_mode() != 2 && one_of(wei_dt, {data_types::u4, data_types::i4}) &&
        !is_u4_shape_allowed(N, K, /*ep_has_eltwise_prod=*/true)) {
        return false;
    }

    const auto* in_layout_ptr = get_dep_layout_if_valid(0);
    if (in_layout_ptr == nullptr || !fc_node.is_valid_output_layout()) {
        return false;
    }
    const auto& in_layout = *in_layout_ptr;
    const auto& out_layout = fc_node.get_output_layout(size_t{0});
    if (in_layout.data_padding || out_layout.data_padding) {
        return false;
    }
    if ((!format::is_default_format(in_layout.format) && in_layout.format != format::any) ||
        (!format::is_default_format(out_layout.format) && out_layout.format != format::any)) {
        return false;
    }

    const auto in_dt = in_layout.data_type;
    const bool valid_in_dt = one_of(in_dt, {data_types::f16, data_types::bf16}) ||
                             (node.is_dynamic() && prim->dynamic_quantized_activation && one_of(in_dt, {data_types::i8, data_types::u8}));
    if (!valid_in_dt) {
        return false;
    }
    if (!one_of(out_layout.data_type, {data_types::f16, data_types::bf16, data_types::f32})) {
        return false;
    }

    // For static nodes, only claim M == 1 so M > 1 static graphs stay on oneDNN.
    if (!node.is_dynamic()) {
        if (in_layout.is_dynamic() || out_layout.is_dynamic()) {
            return false;
        }
        if (in_layout.count() != static_cast<size_t>(K) || out_layout.count() != static_cast<size_t>(N)) {
            return false;
        }
    }

    const bool has_bias = prim->bias.is_valid();
    if (has_bias) {
        const auto* bias_l_ptr = get_dep_layout_if_valid(2);
        if (bias_l_ptr == nullptr) {
            return false;
        }
        const auto& bias_l = *bias_l_ptr;
        if (bias_l.is_dynamic() || bias_l.data_padding || (!format::is_default_format(bias_l.format) && bias_l.format != format::any) ||
            !one_of(bias_l.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
            (bias_l.count() != static_cast<size_t>(N) && bias_l.count() != 1)) {
            return false;
        }
    }

    const size_t scale_dep = has_bias ? 3 : 2;
    if (!prim->decompression_scale.is_valid()) {
        return false;
    }
    const auto* scale_l_ptr = get_dep_layout_if_valid(scale_dep);
    if (scale_l_ptr == nullptr) {
        return false;
    }
    const auto& scale_l = *scale_l_ptr;
    if (!one_of(scale_l.data_type, {data_types::f16, data_types::bf16, data_types::f32})) {
        return false;
    }
    int64_t scale_groups = 0;
    if (!check_decompression_param_layout(scale_l, prim->transpose_b_scale, N, K, false, &scale_groups)) {
        return false;
    }

    if (prim->decompression_zero_point.is_valid() && !prim->decompression_zero_point_scalar.has_value()) {
        const size_t zp_dep = scale_dep + 1;
        const auto* zp_l_ptr = get_dep_layout_if_valid(zp_dep);
        if (zp_l_ptr == nullptr) {
            return false;
        }
        const auto& zp_l = *zp_l_ptr;
        if (zp_dt_mode(zp_l.data_type) < 0) {
            return false;
        }
        if (one_of(zp_l.data_type, {data_types::u4, data_types::i4}) && zp_l.count() > 1 && (N % 2 != 0)) {
            return false;
        }
        int64_t zp_groups = 0;
        if (!check_decompression_param_layout(zp_l, prim->transpose_b_zp, N, K, false, &zp_groups)) {
            return false;
        }
        // Supported ZP granularities: scalar (0), per-channel (1), or matching scale_groups.
        if (zp_groups > 1 && zp_groups != scale_groups) {
            return false;
        }
    }

    if (check_epilogue_ops) {
        const auto ep = parse_epilogue(fc_node.get_fused_primitives());
        if (!ep.has_value()) {
            return false;
        }
        const bool ep_has_eltwise_prod =
            (ep->step0 == PostopStepKind::eltwise_prod || ep->step1 == PostopStepKind::eltwise_prod);
        const bool ep_has_swish =
            (ep->step0 == PostopStepKind::swish || ep->step1 == PostopStepKind::swish);
        if (!node.is_dynamic() && !is_forced && env_gemv_woq_mode() != 2 &&
            one_of(wei_dt, {data_types::u4, data_types::i4}) &&
            !is_u4_shape_allowed(N, K, ep_has_eltwise_prod, ep_has_swish)) {
            return false;
        }
        if (ep->has_other) {
            const auto* other_l_ptr = get_dep_layout_if_valid(ep->other_dep);
            if (other_l_ptr == nullptr) {
                return false;
            }
            const auto& other_l = *other_l_ptr;
            if (other_l.data_padding || (!format::is_default_format(other_l.format) && other_l.format != format::any) ||
                !one_of(other_l.data_type, {data_types::f16, data_types::bf16, data_types::f32})) {
                return false;
            }
            if (other_l.is_static() && other_l.count() != static_cast<size_t>(N) && other_l.count() != 1) {
                return false;
            }
        }
    }

    return true;
}

class GemmGemvWoqOptGenerator : public KernelGenerator {
public:
    GemmGemvWoqOptGenerator() : KernelGenerator("gemm_gemv_woq_opt") {}

    [[nodiscard]] KernelData get_kernel_data(const RuntimeParams& params) const override {
        auto kd = KernelGenerator::get_kernel_data(params);
        kd.code->batch_compilation = false;
        return kd;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            const auto desc = params.typed_desc<fully_connected>();
            const auto& wei_l = params.weights_layout.has_value() ? *params.weights_layout : params.get_input_layout(1);
            int64_t N = 0;
            int64_t K = 0;
            const bool ok = extract_static_nk(wei_l, *desc, &N, &K);
            OPENVINO_ASSERT(ok, "[GPU] gemm_gemv_woq_opt: invalid weight layout in dispatch");

            const size_t scale_dep = desc->bias.is_valid() ? 3 : 2;
            const auto& scale_l = params.get_input_layout(scale_dep);
            const int64_t scale_groups = scale_l.count() <= 1 ? 1 : static_cast<int64_t>(scale_l.count()) / N;
            const int64_t scale_gs = scale_groups <= 1 ? K : (K / scale_groups);
            const bool is_4bit = one_of(wei_l.data_type, {data_types::u4, data_types::i4});
            const bool fast_simd32_u4 = should_use_fast_simd32_u4(params, *desc, N);
            const size_t simd_size = fast_simd32_u4 ? 32 : 16;
            const size_t dev_max_wgs = params.get_device_info().max_work_group_size > 0
                                           ? static_cast<size_t>(params.get_device_info().max_work_group_size)
                                           : size_t{1024};
            const auto tile = select_tile(N, K, is_4bit, scale_gs, simd_size, dev_max_wgs);

            const size_t lws0 = simd_size * tile.wgn_sg * tile.ls;
            const size_t wgn_rows = tile.wgn_sg * tile.rows_per_sg;
            const size_t num_groups = (static_cast<size_t>(N) + wgn_rows - 1) / wgn_rows;

            kd.params.workGroups.local = {lws0, 1, 1};
            kd.params.workGroups.global = {num_groups * lws0, 1, 1};
        }};
    }

protected:
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams&) const override {
        using T = ArgumentDescriptor::Types;
        return {
            {T::INPUT, 0},   // src
            {T::INPUT, 1},   // weights
            {T::INPUT, 2},   // scales
            {T::INPUT, 3},   // zps
            {T::INPUT, 4},   // bias
            {T::INPUT, 5},   // other
            {T::OUTPUT, 0},  // dst
        };
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<fully_connected>();
        const auto& in_l = params.get_input_layout(0);
        const auto& out_l = params.get_output_layout(0);
        const auto& wei_l = params.weights_layout.has_value() ? *params.weights_layout : params.get_input_layout(1);

        int64_t N = 0;
        int64_t K = 0;
        const bool ok = extract_static_nk(wei_l, *desc, &N, &K);
        OPENVINO_ASSERT(ok, "[GPU] gemm_gemv_woq_opt: invalid weight layout in jit");

        const bool has_bias = desc->bias.is_valid();
        const size_t scale_dep = has_bias ? 3 : 2;
        const auto& scale_l = params.get_input_layout(scale_dep);
        int64_t scale_groups = 0;
        const bool scale_ok = check_decompression_param_layout(scale_l, desc->transpose_b_scale, N, K, true, &scale_groups);
        OPENVINO_ASSERT(scale_ok, "[GPU] gemm_gemv_woq_opt: invalid scale layout in jit");

        const int scale_mode = (scale_groups == 0) ? 0 : (scale_groups == 1 ? 1 : 2);
        const int64_t scale_gs = (scale_groups <= 1) ? K : (K / scale_groups);

        int zp_mode = 0;
        int zp_dt = 0;
        float zp_scalar_val = 0.0f;
        bool zp_is_exact_int = true;
        if (desc->decompression_zero_point_scalar.has_value()) {
            zp_mode = 1;
            zp_scalar_val = desc->decompression_zero_point_scalar.value();
            zp_is_exact_int = (std::floor(zp_scalar_val) == zp_scalar_val) && (std::abs(zp_scalar_val) <= 512.0f);
        } else if (desc->decompression_zero_point.is_valid()) {
            const size_t zp_dep = scale_dep + 1;
            const auto& zp_l = params.get_input_layout(zp_dep);
            zp_dt = zp_dt_mode(zp_l.data_type);
            OPENVINO_ASSERT(zp_dt >= 0, "[GPU] gemm_gemv_woq_opt: unsupported zp dtype");
            zp_is_exact_int = one_of(zp_l.data_type, {data_types::u8, data_types::i8, data_types::u4, data_types::i4});
            int64_t zp_groups = 0;
            const bool zp_ok = check_decompression_param_layout(zp_l, desc->transpose_b_zp, N, K, true, &zp_groups);
            OPENVINO_ASSERT(zp_ok, "[GPU] gemm_gemv_woq_opt: invalid zp layout in jit");
            zp_mode = (zp_groups == 0) ? 2 : (zp_groups == 1 ? 3 : 4);
        }

        const bool is_4bit = one_of(wei_l.data_type, {data_types::u4, data_types::i4});
        const bool is_signed = one_of(wei_l.data_type, {data_types::i4, data_types::i8});
        const bool fast_simd32_u4 = should_use_fast_simd32_u4(params, *desc, N);
        const size_t simd_size = fast_simd32_u4 ? 32 : 16;
        const size_t dev_max_wgs = params.get_device_info().max_work_group_size > 0
                                       ? static_cast<size_t>(params.get_device_info().max_work_group_size)
                                       : size_t{1024};
        const auto tile = select_tile(N, K, is_4bit, scale_gs, simd_size, dev_max_wgs);
        const size_t lws_total = simd_size * tile.wgn_sg * tile.ls;

        const size_t dev_max_slm = params.get_device_info().max_local_mem_size > 0
                                       ? static_cast<size_t>(params.get_device_info().max_local_mem_size)
                                       : (64 * 1024);
        const size_t wgn_rows = tile.wgn_sg * tile.rows_per_sg;
        const size_t slm_red_bytes = (tile.ls > 1) ? (wgn_rows * tile.ls * sizeof(float)) : 0;
        const size_t slm_x_bytes = static_cast<size_t>(K) * sizeof(uint16_t);
        const int slm_x_mode = env_gemv_woq_slm_x();
        const bool want_slm_x = (slm_x_mode == 0) ? false : ((slm_x_mode > 0) ? (K <= 32768) : (K > 16384 && K <= 32768));
        const bool use_slm_x = want_slm_x && (slm_x_bytes + slm_red_bytes <= dev_max_slm);

        // Zero-throttling SLM budget on Xe3p:
        //   LWS >= 512: 192 KiB/WG
        //   LWS >= 256:  96 KiB/WG
        //   LWS == 128:  48 KiB/WG
        //   LWS <=  64:  24 KiB/WG
        const size_t g_total = (scale_mode > 1 || zp_mode > 3) ? static_cast<size_t>(std::max<int64_t>(1, K / scale_gs)) : 1;
        const size_t slm_scale_zp_bytes =
            fast_simd32_u4 ? cldnn::align_to(g_total * wgn_rows * sizeof(uint32_t), size_t{16})
                           : (2 * cldnn::align_to(g_total * wgn_rows * sizeof(float), size_t{16}));
        const size_t no_throttle_slm_budget =
            (lws_total >= 512) ? (192 * 1024) : ((lws_total >= 256) ? (96 * 1024) : ((lws_total >= 128) ? (48 * 1024) : (24 * 1024)));
        const size_t effective_slm_budget = std::min(dev_max_slm, no_throttle_slm_budget);
        const size_t total_slm_with_scale_zp = (use_slm_x ? slm_x_bytes : 0) + slm_red_bytes + slm_scale_zp_bytes;
        const int slm_sz_mode = env_gemv_woq_slm_sz();
        const bool use_slm_scale_zp =
            (scale_mode > 1 || zp_mode > 3) &&
            ((slm_sz_mode == 0) ? false
                                : ((slm_sz_mode > 0) ? (total_slm_with_scale_zp <= dev_max_slm)
                                                     : (total_slm_with_scale_zp <= effective_slm_budget)));

        const auto ep = parse_epilogue(params.fused_desc);
        OPENVINO_ASSERT(ep.has_value(), "[GPU] gemm_gemv_woq_opt: unsupported epilogue in jit");

        int bias_dt = 0;
        int bias_scalar = 0;
        if (has_bias) {
            const auto& bias_l = params.bias_layout.has_value() ? *params.bias_layout : params.get_input_layout(2);
            bias_dt = fp_dt_mode(bias_l.data_type);
            bias_scalar = (bias_l.count() == 1) ? 1 : 0;
        }

        int other_dt = 0;
        int other_scalar = 0;
        if (ep->has_other) {
            const auto& other_l = params.get_input_layout(ep->other_dep);
            other_dt = fp_dt_mode(other_l.data_type);
            other_scalar = (other_l.count() == 1) ? 1 : 0;
        }

        const int u4_u_env = env_gemv_woq_u4_u();
        const size_t u4_prefetch_u = (fast_simd32_u4 && u4_u_env >= 2) ? size_t{2} : size_t{1};

        jit.make("GEMV_SIMD", simd_size);
        jit.make("FAST_SIMD32_U4", fast_simd32_u4 ? 1 : 0);
        jit.make("U4_PREFETCH_U", u4_prefetch_u);
        jit.make("N_SIZE", N);
        jit.make("K_SIZE", K);
        jit.make("WGN_SG", tile.wgn_sg);
        jit.make("ROWS_PER_SG", tile.rows_per_sg);
        jit.make("LS", tile.ls);
        jit.make("LWS_TOTAL", lws_total);
        jit.make("K_PER_SLICE", tile.k_per_slice);
        jit.make("USE_SLM_X", use_slm_x ? 1 : 0);
        jit.make("USE_SLM_SCALE_ZP", use_slm_scale_zp ? 1 : 0);
        jit.make("INPUT_IS_BF16", in_l.data_type == data_types::bf16 ? 1 : 0);
        jit.make("WEI_BITS", is_4bit ? 4 : 8);
        jit.make("WEI_SIGNED", is_signed ? 1 : 0);
        jit.make("SCALE_DT_MODE", fp_dt_mode(scale_l.data_type));
        jit.make("SCALE_MODE", scale_mode);
        jit.make("SCALE_GROUP_SIZE", scale_gs);
        jit.make("ZP_MODE", zp_mode);
        jit.make("ZP_DT_MODE", zp_dt);
        jit.make("ZP_SCALAR_VAL", zp_scalar_val);
        jit.make("ZP_IS_EXACT_INT", zp_is_exact_int ? 1 : 0);
        jit.make("HAS_BIAS", has_bias ? 1 : 0);
        jit.make("BIAS_DT_MODE", bias_dt);
        jit.make("BIAS_SCALAR", bias_scalar);
        jit.make("HAS_OTHER", ep->has_other ? 1 : 0);
        jit.make("OTHER_DT_MODE", other_dt);
        jit.make("OTHER_SCALAR", other_scalar);
        jit.make("STEP0_KIND", static_cast<int>(ep->step0));
        jit.make("STEP1_KIND", static_cast<int>(ep->step1));
        jit.make("ACT_BETA", ep->act_beta);
        jit.make("OUTPUT_DT_MODE", fp_dt_mode(out_l.data_type));
        return jit;
    }
};

class FullyConnectedGemvWoqOptImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::FullyConnectedGemvWoqOptImpl)

    Stage::Ptr gemv = make_stage<GemmGemvWoqOptGenerator>();

    FullyConnectedGemvWoqOptImpl() : PrimitiveImplOCL(FullyConnectedGemvWoqOpt::get_type_info_static()) {}
    explicit FullyConnectedGemvWoqOptImpl(const RuntimeParams& params) : FullyConnectedGemvWoqOptImpl() {
        add_stage(gemv, params);
        OPENVINO_ASSERT(has_stage(gemv), "[GPU] gemm_gemv_woq_opt: failed to create kernel stage for ", params.desc->id);
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<FullyConnectedGemvWoqOptImpl>(this);
    }

    // `gemm_gemv_woq_opt` is a static-shape M=1 kernel with no `shape_info` argument;
    // skip `PrimitiveImplOCL::update` (`inst.update_shape_info_tensor`) on prefill -> decode transitions.
    void update(cldnn::primitive_inst&, const RuntimeParams&) override {}

    [[nodiscard]] cldnn::kernel_arguments_data get_arguments(const cldnn::primitive_inst& instance) const override {
        const auto& fc = static_cast<const fully_connected_inst&>(instance);
        const auto& params = *instance.get_impl_params();
        const auto desc = params.typed_desc<fully_connected>();
        const auto ep = parse_epilogue(params.fused_desc);
        OPENVINO_ASSERT(ep.has_value(), "[GPU] gemm_gemv_woq_opt: invalid epilogue in get_arguments");

        const auto in = instance.input_memory_ptr(0);
        const bool has_bias = desc->bias.is_valid();
        const size_t scale_dep = has_bias ? 3 : 2;
        const size_t zp_dep = scale_dep + 1;
        const bool has_zp_buf = desc->decompression_zero_point.is_valid() && !desc->decompression_zero_point_scalar.has_value();

        cldnn::kernel_arguments_data args;
        args.inputs = {
            in,
            fc.weights_memory(),
            instance.dep_memory_ptr(scale_dep),
            has_zp_buf ? instance.dep_memory_ptr(zp_dep) : in,
            has_bias ? fc.bias_memory() : in,
            ep->has_other ? instance.dep_memory_ptr(ep->other_dep) : in,
        };
        args.outputs = {instance.output_memory_ptr(0)};
        return args;
    }
};

// When unit tests force impl_types::ocl, validate() is bypassed and the first OCL manager is called.
// Forward rejected nodes only to OCL managers registered AFTER `self` so we never ping-pong with TernoclInt2.
const ImplementationManager& legacy_ocl_manager(const ImplementationManager& self, shape_types shape_type) {
    bool after_self = false;
    for (const auto& m : ov::intel_gpu::Registry<fully_connected>::get_implementations()) {
        if (m->get_type_info() == self.get_type_info()) {
            after_self = true;
            continue;
        }
        if (after_self && m->get_impl_type() == impl_types::ocl && (m->get_shape_type() & shape_type) == shape_type) {
            return *m;
        }
    }
    OPENVINO_THROW("[GPU] gemm_gemv_woq_opt: no fallback OCL FullyConnected implementation found");
}

}  // namespace

bool FullyConnectedGemvWoqOpt::is_enabled(const device_info& info, bool is_forced) {
    if (info.vendor_id != cldnn::INTEL_VENDOR_ID || !info.supports_immad) {
        return false;
    }
    if (is_forced) {
        return info.arch >= gpu_arch::xe2;
    }
    const int mode = env_gemv_woq_mode();
    if (mode == 0) {
        return false;
    }
    if (mode >= 1) {
        return info.arch >= gpu_arch::xe2;
    }
    return info.arch >= gpu_arch::xe3p && info.dev_type == device_type::discrete_gpu;
}

bool FullyConnectedGemvWoqOpt::accepts_post_op_fusion(program_node& node) {
    for (size_t i = 0; i < node.get_dependencies().size(); ++i) {
        auto [dep, port] = node.get_dependency_with_port(i);
        const auto port_idx = static_cast<size_t>(port);
        if (dep != nullptr && !dep->is_valid_output_layout(port_idx)) {
            dep->get_output_layout(false, port_idx);
        }
    }
    if (!node.is_valid_output_layout()) {
        node.get_output_layout(false);
    }
    return validate_node_common(node, false);
}

bool FullyConnectedGemvWoqOpt::validate_impl(const program_node& node) const {
    return validate_node_common(node, true);
}

bool FullyConnectedGemvWoqOpt::support_shapes(const kernel_impl_params& params) const {
    if (params.input_layouts.size() < 2 || params.output_layouts.empty()) {
        return false;
    }
    const auto& in_l = params.get_input_layout(0);
    const auto& out_l = params.get_output_layout(0);
    if (in_l.is_dynamic() || out_l.is_dynamic() || in_l.data_padding || out_l.data_padding) {
        return false;
    }
    if (!one_of(in_l.data_type, {data_types::f16, data_types::bf16}) ||
        !one_of(out_l.data_type, {data_types::f16, data_types::bf16, data_types::f32})) {
        return false;
    }
    if (!format::is_default_format(in_l.format) || !format::is_default_format(out_l.format)) {
        return false;
    }

    const auto desc = params.typed_desc<fully_connected>();
    const auto& wei_l = params.weights_layout.has_value() ? *params.weights_layout : params.get_input_layout(1);
    int64_t N = 0;
    int64_t K = 0;
    if (!extract_static_nk(wei_l, *desc, &N, &K)) {
        return false;
    }

    // M == 1 decode check: total input elements == K and total output elements == N.
    if (in_l.count() != static_cast<size_t>(K) || out_l.count() != static_cast<size_t>(N)) {
        return false;
    }

    bool forced_other_ocl = false;
    bool is_forced = false;
    if (params.prog != nullptr) {
        is_forced = is_forced_gemv_woq_node(params.prog->get_config(), desc->id, &forced_other_ocl);
        if (forced_other_ocl) {
            return false;
        }
    }
    if (!FullyConnectedGemvWoqOpt::is_enabled(params.get_device_info(), is_forced)) {
        return false;
    }

    const auto ep = parse_epilogue(params.fused_desc);
    if (!ep.has_value()) {
        return false;
    }
    const bool ep_has_eltwise_prod =
        (ep->step0 == PostopStepKind::eltwise_prod || ep->step1 == PostopStepKind::eltwise_prod);
    const bool ep_has_swish =
        (ep->step0 == PostopStepKind::swish || ep->step1 == PostopStepKind::swish);
    if (!is_forced && env_gemv_woq_mode() != 2 &&
        one_of(wei_l.data_type, {data_types::u4, data_types::i4}) &&
        !is_u4_shape_allowed(N, K, ep_has_eltwise_prod, ep_has_swish)) {
        return false;
    }

    const bool has_bias = desc->bias.is_valid();
    if (has_bias) {
        const auto& bias_l = params.bias_layout.has_value() ? *params.bias_layout : params.get_input_layout(2);
        if (bias_l.is_dynamic() || bias_l.data_padding || !format::is_default_format(bias_l.format) ||
            !one_of(bias_l.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
            (bias_l.count() != static_cast<size_t>(N) && bias_l.count() != 1)) {
            return false;
        }
    }

    const size_t scale_dep = has_bias ? 3 : 2;
    if (!desc->decompression_scale.is_valid() || scale_dep >= params.input_layouts.size()) {
        return false;
    }
    const auto& scale_l = params.get_input_layout(scale_dep);
    if (!one_of(scale_l.data_type, {data_types::f16, data_types::bf16, data_types::f32})) {
        return false;
    }
    int64_t scale_groups = 0;
    if (!check_decompression_param_layout(scale_l, desc->transpose_b_scale, N, K, true, &scale_groups)) {
        return false;
    }

    if (desc->decompression_zero_point.is_valid() && !desc->decompression_zero_point_scalar.has_value()) {
        const size_t zp_dep = scale_dep + 1;
        if (zp_dep >= params.input_layouts.size()) {
            return false;
        }
        const auto& zp_l = params.get_input_layout(zp_dep);
        if (zp_dt_mode(zp_l.data_type) < 0) {
            return false;
        }
        if (one_of(zp_l.data_type, {data_types::u4, data_types::i4}) && zp_l.count() > 1 && (N % 2 != 0)) {
            return false;
        }
        int64_t zp_groups = 0;
        if (!check_decompression_param_layout(zp_l, desc->transpose_b_zp, N, K, true, &zp_groups)) {
            return false;
        }
        if (zp_groups > 1 && zp_groups != scale_groups) {
            return false;
        }
    }

    if (ep->has_other) {
        if (ep->other_dep >= params.input_layouts.size()) {
            return false;
        }
        const auto& other_l = params.get_input_layout(ep->other_dep);
        if (other_l.is_dynamic() || other_l.data_padding || !format::is_default_format(other_l.format) ||
            !one_of(other_l.data_type, {data_types::f16, data_types::bf16, data_types::f32}) ||
            (other_l.count() != static_cast<size_t>(N) && other_l.count() != 1)) {
            return false;
        }
    }

    return true;
}

std::unique_ptr<primitive_impl> FullyConnectedGemvWoqOpt::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<fully_connected>());
    if (!validate_impl(node) || !support_shapes(params)) {
        return legacy_ocl_manager(*this, get_shape_type(node)).create_impl(node, params);
    }
    return std::make_unique<FullyConnectedGemvWoqOptImpl>(params);
}

std::unique_ptr<primitive_impl> FullyConnectedGemvWoqOpt::create_impl(const kernel_impl_params& params) const {
    if (!support_shapes(params)) {
        return legacy_ocl_manager(*this, get_shape_type(params)).create_impl(params);
    }
    return std::make_unique<FullyConnectedGemvWoqOptImpl>(params);
}

cldnn::in_out_fmts_t FullyConnectedGemvWoqOpt::query_formats(const program_node& node) const {
    assert(node.is_type<fully_connected>());
    if (!validate_impl(node)) {
        return legacy_ocl_manager(*this, get_shape_type(node)).query_formats(node);
    }
    const auto& fc_node = node.as<fully_connected>();
    const auto& fc_prim = fc_node.get_primitive();
    std::vector<format::type> in_fmts(node.get_dependencies().size(), format::any);
    std::vector<format::type> out_fmts(node.get_outputs_count(), format::any);

    const size_t out_rank = node.get_output_layout(size_t{0}).get_rank();
    const auto default_fmt = format::get_default_format(out_rank);
    const size_t scale_idx = fc_prim->bias.is_valid() ? 3 : 2;
    const size_t zp_idx = scale_idx + 1;

    for (size_t idx = 0; idx < node.get_dependencies().size(); ++idx) {
        const auto [dep_ptr, port] = node.get_dependency_with_port(idx);
        if (dep_ptr == nullptr || dep_ptr->is_constant()) {
            continue;
        }
        const bool is_decomp_param =
            (fc_prim->decompression_scale.is_valid() && idx == scale_idx) ||
            (fc_prim->decompression_zero_point.is_valid() && !fc_prim->decompression_zero_point_scalar.has_value() && idx == zp_idx);
        if (is_decomp_param) {
            const auto port_idx = static_cast<size_t>(port);
            const auto& in_l = std::as_const(*dep_ptr).get_output_layout(port_idx);
            in_fmts[idx] = format::is_blocked(in_l.format) ? format::get_default_format(in_l.get_rank()).value : in_l.format.value;
            continue;
        }
        in_fmts[idx] = default_fmt;
    }
    out_fmts[0] = default_fmt;
    return {in_fmts, out_fmts};
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::FullyConnectedGemvWoqOptImpl)
