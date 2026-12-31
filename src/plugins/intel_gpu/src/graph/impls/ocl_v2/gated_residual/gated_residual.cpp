// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "gated_residual.hpp"

#include <algorithm>
#include <cstdio>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "../primitive_ocl_base.hpp"
#include "../utils/kernel_generator.hpp"
#include "common_utils/jitter.hpp"
#include "intel_gpu/graph/kernel_impl_params.hpp"
#include "intel_gpu/graph/program.hpp"
#include "intel_gpu/primitives/gated_residual.hpp"
#include "intel_gpu/primitives/gated_residual_caps.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "registry/implementation_manager.hpp"

namespace ov::intel_gpu::ocl {

using namespace cldnn;
namespace caps = cldnn::gated_residual_caps;

namespace {

constexpr size_t gr_sg = 16;           // subgroup size == one hardware thread on Xe2+
constexpr size_t gr_wg_size = 16;      // subgroups of the scalar / single-kernel work-groups
constexpr size_t gr_dpas_k_step = 32;  // K consumed per dpas loop step (two K16 slices)
constexpr size_t gr_dpas_n = 16;       // dpas N axis == GRF width on Xe2+
constexpr size_t gr_down_tn = 32;      // low-rank columns per down-projection subgroup
constexpr size_t gr_decode_rows = 32;  // up to here both GEMMs use decode tiling
constexpr size_t gr_read_dpas_tm = 32;
constexpr size_t gr_read_dpas_nt = 2;

size_t get_num_rows(const layout& l, size_t last_dim) {
    const auto count = l.count();
    const auto& ps = l.get_partial_shape();
    OPENVINO_ASSERT(ps.rank().is_static() && ps.size() >= 2 && last_dim <= static_cast<size_t>(std::numeric_limits<int64_t>::max()) &&
                        ps[ps.size() - 1].is_static() && ps[ps.size() - 1] == ov::Dimension(static_cast<int64_t>(last_dim)),
                    "[GPU][OCL] gated_residual: residual width must equal ",
                    last_dim,
                    ", got ",
                    ps);
    OPENVINO_ASSERT(last_dim > 0 && count % last_dim == 0, "[GPU][OCL] gated_residual: input element count is not divisible by the last dimension");
    return count / last_dim;
}

/// Widest elements-per-subgroup tile (a multiple of 16) that evenly divides `width`.
size_t gr_best_tile(size_t width) {
    for (size_t t : {size_t{128}, size_t{64}, size_t{32}, size_t{16}}) {
        if (width % t == 0) {
            return t;
        }
    }
    return 16;
}

/// Chunk (halves) of a K loop over `width` elements, at most 64 (one 128 B block message per lane group).
size_t gr_k_chunk(size_t width) {
    if (width % 64 == 0) {
        return 64;
    }
    return (width % 32 == 0) ? 32 : 16;
}

/// gr_read work-group size in subgroups: Xe2+ runs 32 in 256-GRF mode, which halves the per-row latency of the two GEMVs.
size_t gr_read_wg_size(const cldnn::device_info& info) {
    return info.arch >= gpu_arch::xe2 ? 32 : gr_wg_size;
}

/// Token rows per gr_read work-group: every weight chunk is reused for all of them, so as many as the SLM budget (Rbar f16
/// + t f32 per row) allows. Decode keeps one row per work-group.
size_t gr_read_rows(const gated_residual& desc, const cldnn::device_info& info, bool decode) {
    if (decode) {
        return 1;
    }
    const size_t per_row = (desc.hc_count * desc.hidden_size * 2) + ((desc.lowrank + desc.hc_count + 3) / 4 * 4 * 4);
    const size_t budget = std::min<size_t>(info.max_local_mem_size, 96 * 1024);
    for (size_t rb : {size_t{8}, size_t{4}, size_t{2}}) {
        if (rb * per_row <= budget) {
            return rb;
        }
    }
    return 1;
}

size_t gr_div_up(size_t a, size_t b) {
    return (a + b - 1) / b;
}

size_t largest_divisor_up_to(size_t n, size_t cap) {
    for (size_t d = std::min(n, cap); d > 1; d--) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

/// Weight storage of the READ kernels (GR_W_TYPE): f16, or the compressed forms with f16 scales and optional zero
/// points. u4 stands for the 4-bit types (i4 / u4), u8 for the 8-bit ones (i8 / u8); signedness is gr_weight_signed().
enum class GrWType : int { f16 = 0, u4 = 1, u8 = 2 };

using GrOp = ov::intel_gpu::op::GatedResidual;

/// Row-count regimes of the two dpas GEMM stages: few rows need the K reduction split over a work-group so the weights are
/// streamed by enough threads; the split stops paying off once the token tiles alone fill the GPU. `gemv` is the decode tier
/// of the compressed DOWN_PROJ for up to gr_gemv_rows rows (one 8-token dpas tile); every other kernel treats it as decode.
enum class GrTier { gemv, decode, mid, wide };

constexpr size_t gr_gemv_rows = 8;

bool gr_decode_like(GrTier tier) {
    return tier == GrTier::gemv || tier == GrTier::decode;
}

/// Rows up to which the token tiles alone do not fill the GPU (~4 per EU): the GEMMs split K over a work-group and the f16 READ runs
/// the pipeline rather than the single kernel.
size_t gr_mid_max_rows(const cldnn::device_info& info) {
    return 4 * static_cast<size_t>(info.execution_units_count);
}

GrTier gr_down_tier(size_t num_rows, const cldnn::device_info& info) {
    if (num_rows <= gr_decode_rows) {
        return num_rows <= gr_gemv_rows ? GrTier::gemv : GrTier::decode;
    }
    return num_rows <= gr_mid_max_rows(info) ? GrTier::mid : GrTier::wide;
}

GrTier gr_up_tier(size_t num_rows) {
    return num_rows <= gr_decode_rows ? GrTier::decode : GrTier::wide;
}

struct GrGemmTiling {
    size_t tm;             // tokens per subgroup
    size_t ksplit;         // subgroups of a work-group splitting the K reduction
    size_t lws_y;          // token tiles per work-group (ksplit == 1 only)
    size_t wq_bytes = 32;  // compressed per-subgroup kernels: per-lane weight bytes per load (see gr_wq_kch)
};

GrGemmTiling gr_down_tiling(const gated_residual& desc, const cldnn::device_info& info, GrTier tier, GrWType wtype = GrWType::f16) {
    const size_t cd_steps = desc.hc_count * desc.hidden_size / gr_dpas_k_step;
    const bool compressed = wtype != GrWType::f16;
    // Dequantizing makes every K step longer, so compressed weights want more subgroups splitting K.
    const size_t boost = compressed ? 2 : 1;
    switch (tier) {
    case GrTier::gemv:
    case GrTier::decode: {
        // the compressed gemv tier uses one 8-token tile per subgroup, which halves the unpack / dpas work
        const size_t tm = compressed && tier == GrTier::gemv ? size_t{8} : size_t{16};
        const size_t ksplit = largest_divisor_up_to(cd_steps, 8 * boost);
        const size_t wgs = (desc.lowrank / gr_dpas_n) + (desc.produce_write_gate ? 1 : 0);
        if (tier == GrTier::gemv && wtype == GrWType::u8 && wgs < info.execution_units_count / 8 && 32 * gr_sg <= info.max_work_group_size) {
            // Fewer column tiles than cores (EUs / 8) leave a core per work-group: 32 K subgroups (all a core holds with 256 GRF)
            // keep more of its loads in flight.
            return {tm, largest_divisor_up_to(cd_steps, 32), 1};
        }
        if (tier == GrTier::gemv && wtype == GrWType::u4) {
            // Wide 4-bit DOWN_PROJs whose split fills more than 3/4 of the resident subgroups (4 per EU with 256 GRF) stream
            // faster as fewer, longer K segments read 64 B per lane, filling at most 2/3 of them in one wave.
            const size_t resident = 4 * static_cast<size_t>(info.execution_units_count);
            if (4 * wgs * ksplit > 3 * resident) {
                return {tm, largest_divisor_up_to(cd_steps, std::max<size_t>(1, 2 * resident / (3 * wgs))), 1, 64};
            }
        }
        return {tm, ksplit, 1};
    }
    case GrTier::mid:
        return {32, largest_divisor_up_to(cd_steps, (info.execution_units_count >= 128 ? 4 : 2) * boost), 1};
    default:
        return {32, 1, 1};
    }
}

GrGemmTiling gr_up_tiling(const gated_residual& desc, const cldnn::device_info& info, GrTier tier, GrWType wtype) {
    if (!gr_decode_like(tier)) {
        return {16, 1, 8};
    }
    // Narrow D leaves few column tiles; split L until there are ~2 subgroups per EU. Compressed weights move fewer bytes per
    // K step and split further: u4 down to two K32 steps per subgroup, u8 down to one.
    const bool compressed = wtype != GrWType::f16;
    const size_t col_tiles = desc.hidden_size / gr_dpas_n;
    const size_t eu = info.execution_units_count;
    const size_t steps = desc.lowrank / gr_dpas_k_step;
    size_t cap = 2 * eu / col_tiles;
    if (wtype == GrWType::u8) {
        cap = steps;
    } else if (compressed) {
        cap = std::min(gr_div_up(8 * eu, col_tiles), steps / 2);
    }
    // f16 reads every W_up byte once per token tile, so a 16-token tile halves that traffic; the compressed kernels unpack the
    // weights again per tile and keep 8.
    return {compressed ? size_t{8} : size_t{16}, largest_divisor_up_to(steps, std::max<size_t>(1, cap)), 1};
}

/// Kernel name suffix of a pipeline GEMM stage, e.g. "down_q_mid" or "up_pd_decode".
std::string gr_tier_suffix(GrTier tier, bool down, bool q, bool pd) {
    static constexpr const char* tiers[] = {"_gemv", "_decode", "_mid", ""};
    std::string variant;
    if (pd) {
        variant = "_pd";
    } else if (q) {
        variant = "_q";
    }
    return std::string(down ? "down" : "up") + variant + tiers[static_cast<size_t>(tier)];
}

/// Whether the READ runs on the systolic kernels instead of the fused scalar gr_read kernel.
bool can_use_dpas_gr_read(const RuntimeParams& params) {
    return caps::uses_dpas_read(params.typed_desc<gated_residual>()->lowrank,
                                caps::uses_dpas_kernels(params.get_device_info(), params.get_program().get_config()));
}

GrWType gr_weight_type(const RuntimeParams& params) {
    const auto dt = params.get_input_layout(2).data_type;
    if (dt == ov::element::u4 || dt == ov::element::i4) {
        return GrWType::u4;
    }
    return dt == ov::element::u8 || dt == ov::element::i8 ? GrWType::u8 : GrWType::f16;
}

bool gr_weight_signed(const RuntimeParams& params) {
    const auto dt = params.get_input_layout(2).data_type;
    return dt == ov::element::i4 || dt == ov::element::i8;
}

/// Input form of a READ node (the op validated that its input count is one of the forms).
GrOp::ReadLayout gr_read_layout(const RuntimeParams& params) {
    const auto desc = params.typed_desc<gated_residual>();
    const auto layout = GrOp::read_layout(GrOp::read_input_count(desc->mode, params.get_input_layout_size()), desc->produce_write_gate);
    OPENVINO_ASSERT(layout.has_value(), "[GPU][OCL] gated_residual: unexpected number of inputs ", params.get_input_layout_size());
    return *layout;
}

ArgumentDescriptor gr_input(size_t idx) {
    return {ArgumentDescriptor::Types::INPUT, static_cast<uint32_t>(idx)};
}

ArgumentDescriptor gr_output(size_t idx) {
    return {ArgumentDescriptor::Types::OUTPUT, static_cast<uint32_t>(idx)};
}

bool gr_fused_write(const RuntimeParams& params) {
    return params.typed_desc<gated_residual>()->mode == gated_residual::Mode::WRITE_READ;
}

/// The residual the READ kernels read: input 0, or R' (the WRITE half's output) of a WRITE_READ node.
ArgumentDescriptor gr_residual_arg(const gated_residual& desc) {
    if (desc.mode == gated_residual::Mode::WRITE_READ) {
        return gr_output(GrOp::residual_output_idx(desc.produce_write_gate));
    }
    return gr_input(GrOp::ReadInputIdx::RESIDUAL);
}

/// Y, S_prev and R' of a WRITE_READ whose DOWN_PROJ applies the WRITE itself. R' is its own output and must not alias the residual
/// input: work-group 0 of the DOWN_PROJ stores R' while the other work-groups still read R, with no ordering between work-groups.
void push_fused_write_args(const RuntimeParams& params, Arguments& args) {
    const auto desc = params.typed_desc<gated_residual>();
    const size_t input_count = params.get_input_layout_size();
    args.push_back(gr_input(GrOp::sublayer_y_idx(desc->mode, input_count)));
    args.push_back(gr_input(GrOp::write_gate_idx(desc->mode, input_count)));
    args.push_back(gr_output(GrOp::residual_output_idx(desc->produce_write_gate)));
}

ArgumentDescriptor gr_scratch(size_t idx) {
    return {ArgumentDescriptor::Types::INTERNAL_BUFFER, static_cast<uint32_t>(idx)};
}

ArgumentDescriptor gr_num_rows_arg() {
    return {ArgumentDescriptor::Types::SCALAR, 0};
}

/// The kernels always take a zp argument; without zero points the scale buffer is bound instead and never read (GR_HAS_ZP == 0).
ArgumentDescriptor gr_zp_arg(const GrOp::ReadLayout& layout, size_t zp_idx, size_t scale_idx) {
    return gr_input(layout.has_zp ? zp_idx : scale_idx);
}

size_t gr_weight_bits(GrWType t) {
    return t == GrWType::u4 ? 4 : 8;
}

/// K values one lane loads per step from its weight row (K32 slices are dequantized one by one out of the raw registers).
/// Wider loads fill whole cache lines (u4 reads only 16 B per K32 otherwise) but cost registers, so `max_bytes` is chosen per
/// kernel; the width must divide the K range a subgroup walks and keep every load inside one aligned block of the row.
size_t gr_wq_kch(GrWType t, size_t segment, size_t row_k, size_t max_bytes) {
    const size_t bits = gr_weight_bits(t);
    for (size_t bytes : {size_t{64}, size_t{32}, size_t{16}}) {
        const size_t kch = bytes * 8 / bits;
        if (bytes <= max_bytes && kch >= 32 && segment % kch == 0 && row_k % kch == 0) {
            return kch;
        }
    }
    return 32;
}

constexpr size_t gr_wq_up_load_bytes = 64;    // UP: a lane loads up to one cache line of its row per step
constexpr size_t gr_wq_dpas_load_bytes = 32;  // gr_read_dpas is register bound

/// Compressed READ above the decode regime: `st` token subgroups (and `ks` K subgroups) of one work-group dequantize
/// every weight slice once into SLM and all of them run their dpas on it, instead of each token subgroup dequantizing the
/// weights again. The decode tier keeps the per-subgroup dequantization (one or two token tiles, nothing to share).
struct GrQShare {
    size_t st;  // token subgroups per work-group
    size_t ks;  // K subgroups per work-group
};

GrQShare gr_down_q_share(const gated_residual& desc, GrTier tier) {
    const size_t cd_steps = desc.hc_count * desc.hidden_size / gr_dpas_k_step;
    return tier == GrTier::mid ? GrQShare{4, largest_divisor_up_to(cd_steps, 4)} : GrQShare{8, 1};
}

constexpr size_t gr_up_q_st = 4;

/// Group size along K (K / G) of the weight whose f16 scale is input `scale_idx`.
size_t gr_group_size(const RuntimeParams& params, size_t scale_idx, size_t k) {
    const auto& ps = params.get_input_layout(scale_idx).get_partial_shape();
    OPENVINO_ASSERT(ps.rank().is_static() && ps.size() == 2 && ps[0].is_static(), "[GPU][OCL] gated_residual: the scale must be a static [G, N] tensor");
    return caps::derive_group_size(k, static_cast<size_t>(ps[0].get_length()));
}

/// GR_<prefix>_KCH / _NRAW / _RB / _GS32 (group size in K32 slices) / _PERCH (one group) of one weight matrix [N, K].
void add_wq_matrix_constants(JitConstants& jit, const std::string& prefix, GrWType t, size_t kch, size_t row_k, size_t group_size) {
    jit.make(prefix + "_KCH", kch);
    jit.make(prefix + "_NRAW", kch * gr_weight_bits(t) / 32);
    jit.make(prefix + "_RB", row_k * gr_weight_bits(t) / 8);
    jit.make(prefix + "_GS32", group_size / gr_dpas_k_step);
    jit.make(prefix + "_PERCH", group_size == row_k ? 1 : 0);
}

/// Weight format of a compressed kernel: bit width class, signedness and whether there are zero points.
void add_wq_format_constants(JitConstants& jit, const RuntimeParams& params) {
    jit.make("GR_W_TYPE", static_cast<int>(gr_weight_type(params)));
    jit.make("GR_W_SIGNED", gr_weight_signed(params) ? 1 : 0);
    jit.make("GR_HAS_ZP", gr_read_layout(params).has_zp ? 1 : 0);
}

/// Float as an OpenCL C literal with full single precision (an unsuffixed literal would be a double). Always in exponent
/// notation: "%g" prints integral values without a decimal point ("1f"), which is not a floating constant.
JitConstant float_constant(const std::string& name, float value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.9ef", static_cast<double>(value));
    return JitConstant(name, buf);
}

void push_num_rows(KernelData& kd, size_t num_rows) {
    kd.params.scalars.clear();
    scalar_desc s;
    s.t = scalar_desc::Types::UINT32;
    s.v.u32 = static_cast<uint32_t>(num_rows);
    kd.params.scalars.push_back(s);
}

size_t rows_of(const RuntimeParams& params, const gated_residual& desc) {
    return get_num_rows(params.get_input_layout(0), desc.hc_count * desc.hidden_size);
}

// ---------------------------------------------------------------------------
// Kernel selection
// ---------------------------------------------------------------------------

/// READ kernels (the GPU_GR_KERNEL_SELECTION debug option). `auto`: the row count picks between the 3-dispatch pipeline and
/// the single kernel. `ocl3` / `single` force one of them. `scalar`: the scalar gr_read kernel (caps::uses_dpas_kernels is false).
enum class GrPath { automatic, ocl3, single, scalar };

GrPath gr_kernel_selection(const RuntimeParams& params) {
    static constexpr std::pair<std::string_view, GrPath> paths[] = {
        {"auto", GrPath::automatic},
        {"ocl3", GrPath::ocl3},
        {"single", GrPath::single},
        {"scalar", GrPath::scalar},
    };
    const auto name = GPU_DEBUG_VALUE_OR(params.get_program().get_config().get_gr_kernel_selection(), std::string("auto"));
    for (const auto& [key, path] : paths) {
        if (name == key) {
            return path;
        }
    }
    OPENVINO_ASSERT(name.empty(), "[GPU][OCL] gated_residual: unknown GPU_GR_KERNEL_SELECTION '", name, "'");
    return GrPath::automatic;
}

/// A compressed READ above this many rows dequantizes both matrices into f16 scratch first and runs the f16 kernels: below
/// ~4 rows per EU the dequantizing GEMM kernels win, above ~5 rows per EU the f16 single kernel (no Rbar / T scratch traffic,
/// weights hot in cache) does. The GPU_GR_PD_ROW_THRESHOLD debug option overrides it.
size_t gr_pd_min_rows(const RuntimeParams& params) {
    const int64_t rows = GPU_DEBUG_VALUE_OR(params.get_program().get_config().get_gr_pd_row_threshold(), int64_t{-1});
    return rows >= 0 ? static_cast<size_t>(rows) : 5 * static_cast<size_t>(params.get_device_info().execution_units_count);
}

/// Rows whose Rbar scratch (rows * C*D * 2 bytes) of the compressed 3-dispatch pipeline fits the GPU_GR_SCRATCH_LIMIT_MB limit;
/// above them the compressed single kernel (Rbar in SLM, dequantizing per token tile) runs instead.
size_t gr_q_scratch_max_rows(const RuntimeParams& params) {
    const auto desc = params.typed_desc<gated_residual>();
    const size_t limit = GPU_DEBUG_VALUE_OR(params.get_program().get_config().get_gr_scratch_limit_mb(), size_t{256}) << 20;
    return limit / (desc->hc_count * desc->hidden_size * 2);
}

/// Above the mid tier the single systolic kernel gr_read_dpas beats the 3-dispatch pipeline and needs no scratch; below it the
/// pipeline's split-K tiers parallelize better.
bool gr_single_f16(const RuntimeParams& params, GrPath path, size_t rows) {
    return params.typed_desc<gated_residual>()->hidden_size % 32 == 0 &&
           (path == GrPath::single || (path == GrPath::automatic && rows > gr_mid_max_rows(params.get_device_info())));
}

bool gr_single_q(const RuntimeParams& params, GrPath path, size_t rows) {
    return params.typed_desc<gated_residual>()->hidden_size % 32 == 0 &&
           (path == GrPath::single || (path == GrPath::automatic && rows > gr_q_scratch_max_rows(params)));
}

/// The dispatches of one READ on the dpas path for `rows` token rows.
struct ReadPlan {
    bool q = false;              // compressed weights
    GrTier tier = GrTier::wide;  // DOWN_PROJ tier of the 3-dispatch pipeline
    bool pd = false;             // both matrices dequantized into f16 scratch first
    bool single = false;         // one gr_read_dpas dispatch
    bool gate_dispatch = false;  // separate write-gate dispatch (compressed weights, shared DOWN_PROJ)
    bool dq_inject = false;      // compressed W_inject dequantized into f16 scratch
};

ReadPlan read_plan(const RuntimeParams& params, size_t rows) {
    const auto desc = params.typed_desc<gated_residual>();
    const auto path = gr_kernel_selection(params);
    ReadPlan p;
    p.q = gr_weight_type(params) != GrWType::f16;
    p.tier = gr_down_tier(rows, params.get_device_info());
    const bool gate_q = p.q && desc->produce_write_gate;
    // The compressed single kernel has no write-gate tile: with a write gate that regime predequantizes as well.
    const bool single_q = p.q && gr_single_q(params, path, rows);
    p.pd = p.q && (rows > gr_pd_min_rows(params) || (gate_q && single_q));
    p.single = p.q && !p.pd ? single_q : gr_single_f16(params, path, rows);
    p.gate_dispatch = gate_q && !p.pd && !p.single && !gr_decode_like(p.tier);
    p.dq_inject = gate_q && (p.pd || p.gate_dispatch);
    return p;
}

/// 4-bit decode GEMMs unpack their weights in a permuted K order and read Rbar / T stored with the same permutation (GR_KP). The
/// decode RBAR cannot know the row count of a dynamic shape, so this holds only when no decode row count takes the predequantized,
/// or single-kernel path; each of them holds for the largest decode row count if it holds for any.
bool gr_decode_kperm(const RuntimeParams& params) {
    // the decode RBAR permutes in registers: 128-half chunks, 8 halves per lane
    if (gr_weight_type(params) != GrWType::u4 || gr_best_tile(params.typed_desc<gated_residual>()->hidden_size) != 128) {
        return false;
    }
    const auto p = read_plan(params, gr_decode_rows);
    return !p.pd && !p.single;
}

/// The gemv tier of compressed weights folds RBAR into its DOWN_PROJ (GR_FUSED_RBAR), which saves a dispatch per call: each
/// subgroup holds its K range (at most 256 per token row, in registers) inside one branch, so the branch norms reduce inside the
/// work-group.
bool gr_fused_rbar(const RuntimeParams& params, const ReadPlan& p) {
    if (!p.q || p.pd || p.single || p.tier != GrTier::gemv || gr_decode_kperm(params)) {
        return false;
    }
    const auto desc = params.typed_desc<gated_residual>();
    const size_t cd = desc->hc_count * desc->hidden_size;
    const auto tiling = gr_down_tiling(*desc, params.get_device_info(), GrTier::gemv, gr_weight_type(params));
    const size_t kpt = cd / tiling.ksplit;
    return kpt <= 256 && desc->hidden_size % kpt == 0;
}

// K per subgroup of the one-token DOWN_PROJ (one 256 B block read per row): twice the subgroups of 512 B segments, each loading half
// the activations next to its weights, which ran faster
constexpr size_t gr_g1_seg = 256;
constexpr size_t gr_g1_rpw = 4;  // its rows per work-group
constexpr size_t gr_u1_dps = 2;  // channels per subgroup of the one-token UP_PROJ

/// One token with 8-bit per-channel weights runs a plain GEMV pair instead of the dpas pipeline (GR_DOWN_GEMV1 / GR_UP_GEMV1): its DOWN_PROJ
/// reads every weight row as contiguous blocks over more work-groups and has RBAR (and the WRITE) folded in without waiting for
/// the norms, which scale its row sums at the end.
bool gr_gemv1(const RuntimeParams& params, size_t rows) {
    if (rows != 1 || gr_weight_type(params) != GrWType::u8) {
        return false;
    }
    const auto desc = params.typed_desc<gated_residual>();
    const size_t cd = desc->hc_count * desc->hidden_size;
    const auto lr = desc->lowrank;
    if (desc->hidden_size % gr_g1_seg != 0 || (cd / gr_g1_seg) * gr_sg > params.get_device_info().max_work_group_size ||
        (lr != 128 && lr != 256 && lr != 512)) {
        return false;
    }
    const auto p = read_plan(params, rows);
    if (p.pd || p.single || gr_group_size(params, GrOp::ReadInputIdx::SCALE_DOWN, cd) != cd || gr_group_size(params, GrOp::ReadInputIdx::SCALE_UP, lr) != lr) {
        return false;
    }
    return !desc->produce_write_gate || gr_group_size(params, gr_read_layout(params).scale_inject, cd) == cd;
}

/// Row counts on both sides of every threshold of read_plan() and of the stage variants. The stages are a step function of the
/// row count, so these yield every stage some row count runs (what a dynamic shape has to build).
std::vector<size_t> gr_routing_rows(const RuntimeParams& params) {
    const size_t thresholds[] = {
        gr_gemv_rows,
        gr_decode_rows,
        gr_mid_max_rows(params.get_device_info()),
        gr_pd_min_rows(params),
        gr_q_scratch_max_rows(params),
    };
    std::vector<size_t> rows = {1};
    for (const size_t t : thresholds) {
        rows.push_back(std::max<size_t>(1, t));
        rows.push_back(t + 1);
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

/// Common base of the stages: the kernels take their geometry from JIT constants and `num_rows`, never from shape_info or the
/// INPUT0_* layout macros, so only the base JIT constants are used.
class GrGenerator : public KernelGenerator {
public:
    GrGenerator(std::string_view template_name, std::string_view suffix, bool large_grf = true)
        : KernelGenerator(template_name, suffix),
          m_large_grf(large_grf) {}

protected:
    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        auto options = KernelGenerator::get_build_options(params);
        if (m_large_grf && params.get_device_info().arch >= gpu_arch::xe_hpg) {
            options += " -cl-intel-256-GRF-per-thread";
        }
        return options;
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = make_base_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        jit.make("SUBGROUP_SIZE", gr_sg);
        jit.make("GR_BRANCHES", desc->hc_count);
        jit.make("GR_HIDDEN", desc->hidden_size);
        return jit;
    }

    static void add_norm_constants(JitConstants& jit, const gated_residual& desc) {
        jit.add(float_constant("GR_EPS", desc.epsilon));
    }

    /// Arguments of the single-dispatch READ kernels: residual [, Y, write_gate_in, residual_out], norm weight, W_down, W_up
    /// [, their scales and zero points] [, W_inject [, its scale and zero point]], mixed [, write gate], num_rows. `pd`: the f16
    /// scratch copies of the compressed weights are read; `gate`: the kernel computes the write gate.
    [[nodiscard]] static Arguments read_arguments(const gated_residual& desc,
                                                  const GrOp::ReadLayout& layout,
                                                  GrWType wtype,
                                                  bool pd,
                                                  bool gate,
                                                  bool fused_write = false,
                                                  size_t input_count = 0) {
        using Idx = GrOp::ReadInputIdx;
        Arguments args;
        if (fused_write) {
            args.push_back(gr_input(Idx::RESIDUAL));
            args.push_back(gr_input(GrOp::sublayer_y_idx(desc.mode, input_count)));
            args.push_back(gr_input(GrOp::write_gate_idx(desc.mode, input_count)));
            args.push_back(gr_output(GrOp::residual_output_idx(desc.produce_write_gate)));
        } else {
            args.push_back(gr_residual_arg(desc));
        }
        args.push_back(gr_input(Idx::NORM_WEIGHT));
        if (pd) {
            args.push_back(gr_scratch(GatedResidualInternalBufIdx::WD_F16));
            args.push_back(gr_scratch(GatedResidualInternalBufIdx::WU_F16));
        } else {
            args.push_back(gr_input(Idx::W_DOWN));
            args.push_back(gr_input(Idx::W_UP));
        }
        if (wtype != GrWType::f16) {
            args.push_back(gr_input(Idx::SCALE_DOWN));
            args.push_back(gr_input(Idx::SCALE_UP));
            args.push_back(gr_zp_arg(layout, Idx::ZP_DOWN, Idx::SCALE_DOWN));
            args.push_back(gr_zp_arg(layout, Idx::ZP_UP, Idx::SCALE_UP));
        }
        if (gate) {
            if (pd) {
                args.push_back(gr_scratch(GatedResidualInternalBufIdx::WI_F16));
            } else {
                args.push_back(gr_input(layout.w_inject));
                if (wtype != GrWType::f16) {
                    args.push_back(gr_input(layout.scale_inject));
                    args.push_back(gr_zp_arg(layout, layout.zp_inject, layout.scale_inject));
                }
            }
        }
        args.push_back(gr_output(0));  // mixed
        if (gate) {
            args.push_back(gr_output(1));  // write gate S
        }
        args.push_back(gr_num_rows_arg());
        return args;
    }

private:
    bool m_large_grf;
};

// ---------------------------------------------------------------------------
// READ / MIX, fused scalar kernel
// ---------------------------------------------------------------------------
class GrReadGenerator : public GrGenerator {
public:
    explicit GrReadGenerator(bool decode = false) : GrGenerator("gr_read", decode ? "decode" : "wide"), m_decode(decode) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        add_norm_constants(jit, *desc);
        jit.make("GR_LOWRANK", desc->lowrank);
        jit.make("GR_PRODUCE_WRITE_GATE", desc->produce_write_gate ? 1 : 0);
        jit.make("GR_WG_SIZE", gr_read_wg_size(params.get_device_info()));
        jit.make("GR_READ_ROWS", gr_read_rows(*desc, params.get_device_info(), m_decode));
        jit.make("GR_NV_D", gr_k_chunk(desc->hidden_size) / 16);
        jit.make("GR_NV_C", gr_k_chunk(desc->hc_count * desc->hidden_size) / 16);
        jit.make("GR_NV_L", gr_k_chunk(desc->lowrank) / 16);
        if (gr_weight_type(params) != GrWType::f16) {
            const size_t cd = desc->hc_count * desc->hidden_size;
            add_wq_format_constants(jit, params);
            jit.make("GR_RD_GSD", gr_group_size(params, GrOp::ReadInputIdx::SCALE_DOWN, cd));
            jit.make("GR_RD_GSU", gr_group_size(params, GrOp::ReadInputIdx::SCALE_UP, desc->lowrank));
            if (desc->produce_write_gate) {
                jit.make("GR_RD_GSI", gr_group_size(params, gr_read_layout(params).scale_inject, cd));
            }
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        const auto desc = params.typed_desc<gated_residual>();
        return read_arguments(*desc, gr_read_layout(params), gr_weight_type(params), false, desc->produce_write_gate);
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[decode = m_decode](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            const size_t wg = gr_read_wg_size(params.get_device_info());
            const size_t rows_per_wg = gr_read_rows(*desc, params.get_device_info(), decode);

            auto& wgs = kd.params.workGroups;
            wgs.global = {wg * gr_sg, std::max<size_t>(1, gr_div_up(num_rows, rows_per_wg)), 1};
            wgs.local = {wg * gr_sg, 1, 1};
            push_num_rows(kd, num_rows);
        }};
    }

private:
    bool m_decode;
};

// ---------------------------------------------------------------------------
// READ / MIX, single systolic kernel (many rows)
// ---------------------------------------------------------------------------
class GrReadDpasGenerator : public GrGenerator {
public:
    static const char* variant_name(bool q, bool pd) {
        if (q) {
            return "q";
        }
        return pd ? "pd" : "";
    }

    explicit GrReadDpasGenerator(bool q = false, bool pd = false) : GrGenerator("gr_read_dpas", variant_name(q, pd)), m_q(q), m_pd(pd) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        add_norm_constants(jit, *desc);
        jit.make("GR_LOWRANK", desc->lowrank);
        jit.make("GR_PRODUCE_WRITE_GATE", gate(params) ? 1 : 0);
        jit.make("GR_WG_SIZE", gr_wg_size);
        jit.make("GR_RD_TM", gr_read_dpas_tm);
        jit.make("GR_RD_NT", gr_read_dpas_nt);
        jit.make("GR_NV_KD", (desc->hidden_size % 128 == 0 ? 128 : 32) / 16);
        const size_t cd = desc->hc_count * desc->hidden_size;
        const size_t slm_bytes = (desc->hc_count * gr_read_dpas_tm * 4) + (gr_read_dpas_tm * desc->lowrank * 2);
        // Larger SLM footprints shrink L1, which phase 2 relies on to share the residual tile between subgroups.
        const size_t slm_limit = std::min<size_t>(params.get_device_info().max_local_mem_size, 64 * 1024);
        int slm_gain = 0;
        if (slm_bytes + (cd * 4) <= slm_limit) {
            slm_gain = 2;
        } else if (slm_bytes + ((cd + 48) * 2) <= slm_limit) {
            slm_gain = 1;
        }
        jit.make("GR_RD_SLM_GAIN", slm_gain);
        // the predequantized W_down / W_up scratch are written in packed K32 tile layouts (GrDequantGenerator)
        jit.make("GR_WD_PACKED", m_pd ? 1 : 0);
        jit.make("GR_WU_PACKED", m_pd ? 1 : 0);
        jit.make("GR_RD_FUSED_WRITE", desc->mode == gated_residual::Mode::WRITE_READ ? 1 : 0);
        if (m_q) {
            const auto wtype = gr_weight_type(params);
            add_wq_format_constants(jit, params);
            add_wq_matrix_constants(jit,
                                    "GR_WD",
                                    wtype,
                                    gr_wq_kch(wtype, desc->hidden_size, cd, gr_wq_dpas_load_bytes),
                                    cd,
                                    gr_group_size(params, GrOp::ReadInputIdx::SCALE_DOWN, cd));
            add_wq_matrix_constants(jit,
                                    "GR_WU",
                                    wtype,
                                    gr_wq_kch(wtype, desc->lowrank, desc->lowrank, gr_wq_dpas_load_bytes),
                                    desc->lowrank,
                                    gr_group_size(params, GrOp::ReadInputIdx::SCALE_UP, desc->lowrank));
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        const auto desc = params.typed_desc<gated_residual>();
        return read_arguments(*desc,
                              gr_read_layout(params),
                              m_q ? gr_weight_type(params) : GrWType::f16,
                              m_pd,
                              gate(params),
                              desc->mode == gated_residual::Mode::WRITE_READ,
                              params.get_input_layout_size());
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            if (desc->mode == gated_residual::Mode::WRITE_READ) {
                const size_t input_count = params.get_input_layout_size();
                OPENVINO_ASSERT(params.get_input_layout(GrOp::sublayer_y_idx(desc->mode, input_count)).count() == num_rows * desc->hidden_size &&
                                    params.get_input_layout(GrOp::write_gate_idx(desc->mode, input_count)).count() == num_rows * desc->hc_count,
                                "[GPU][OCL] gated_residual (WRITE): sub-layer output and write gate must have one row per residual row");
            }
            auto& wgs = kd.params.workGroups;
            wgs.global = {gr_wg_size * gr_sg, std::max<size_t>(1, gr_div_up(num_rows, gr_read_dpas_tm)), 1};
            wgs.local = {gr_wg_size * gr_sg, 1, 1};
            push_num_rows(kd, num_rows);
        }};
    }

private:
    /// The kernel has the write-gate column tile for f16 weights only: a compressed READ computes the gate in the pipeline or,
    /// predequantized (`pd`), in this kernel on the dequantized W_inject.
    [[nodiscard]] bool gate(const RuntimeParams& params) const {
        return params.typed_desc<gated_residual>()->produce_write_gate && !m_q;
    }

    bool m_q;
    bool m_pd;
};

// ---------------------------------------------------------------------------
// WRITE / COMBINE
// ---------------------------------------------------------------------------
class GrWriteGenerator : public GrGenerator {
public:
    GrWriteGenerator() : GrGenerator("gr_write", "", /*large_grf=*/false) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        const size_t tile = gr_best_tile(desc->hidden_size);
        jit.make("GR_WRITE_TILE", tile);
        jit.make("GR_WRITE_NV", tile / 16);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        const auto desc = params.typed_desc<gated_residual>();
        const size_t input_count = params.get_input_layout_size();
        const bool fused = desc->mode == gated_residual::Mode::WRITE_READ;
        return {gr_input(GrOp::WriteInputIdx::RESIDUAL),
                gr_input(GrOp::sublayer_y_idx(desc->mode, input_count)),
                gr_input(GrOp::write_gate_idx(desc->mode, input_count)),
                gr_output(fused ? GrOp::residual_output_idx(desc->produce_write_gate) : 0),
                gr_num_rows_arg()};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            // Dynamic dims cannot be proven equal at compile time; the kernel indexes Y and the gate by the residual's row.
            const size_t input_count = params.get_input_layout_size();
            OPENVINO_ASSERT(params.get_input_layout(GrOp::sublayer_y_idx(desc->mode, input_count)).count() == num_rows * desc->hidden_size &&
                                params.get_input_layout(GrOp::write_gate_idx(desc->mode, input_count)).count() == num_rows * desc->hc_count,
                            "[GPU][OCL] gated_residual (WRITE): sub-layer output and write gate must have one row per residual row");
            const size_t tile = gr_best_tile(desc->hidden_size);
            auto& wgs = kd.params.workGroups;
            wgs.global = {gr_div_up(desc->hidden_size, tile) * gr_sg, num_rows, 1};
            wgs.local = {gr_sg, 1, 1};
            push_num_rows(kd, num_rows);
        }};
    }
};

// ---------------------------------------------------------------------------
// 3-dispatch systolic pipeline: all three stages compile gr_read_pipeline.cl with a different GR_PIPELINE_STAGE
// ---------------------------------------------------------------------------
class GrRbarGenerator : public GrGenerator {
public:
    explicit GrRbarGenerator(bool decode = false) : GrGenerator("gr_read_pipeline", decode ? "rbar_decode" : "rbar"), m_decode(decode) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        const size_t ch = gr_best_tile(desc->hidden_size);
        jit.make("GR_PIPELINE_STAGE", 0);
        add_norm_constants(jit, *desc);
        jit.make("GR_CH", ch);
        jit.make("GR_NV_CH", ch / 16);
        const size_t nch = desc->hidden_size / ch;
        const size_t s = rbar_split(*desc, m_decode);
        jit.make("GR_NCH", nch);
        jit.make("GR_RB_S", s);
        // Gain chunks are independent of the norm: preload up to 16 (64 GRFs) while the row is still being reduced.
        jit.make("GR_GPF", desc->hidden_size <= 2560 ? std::min<size_t>(nch / s, 16) : 0);
        jit.make("GR_KPERM", m_decode && gr_decode_kperm(params) ? 1 : 0);
        return jit;
    }

    /// Subgroups sharing one branch row. Decode has a work-group per row and little else to run, so the row is split down to
    /// 4 chunks per subgroup; with more rows the SLM reduction only adds latency.
    static size_t rbar_split(const gated_residual& desc, bool decode) {
        const size_t nch = desc.hidden_size / gr_best_tile(desc.hidden_size);
        if (!decode) {
            return 1;
        }
        return largest_divisor_up_to(nch, std::min(std::max<size_t>(1, nch / 4), std::max<size_t>(1, 32 / desc.hc_count)));
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using Idx = GrOp::ReadInputIdx;
        return {gr_residual_arg(*params.typed_desc<gated_residual>()),
                gr_input(Idx::NORM_WEIGHT),
                gr_scratch(GatedResidualInternalBufIdx::RBAR),
                gr_num_rows_arg()};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[decode = m_decode](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            auto& wgs = kd.params.workGroups;
            // S subgroups per (branch, row) reduce the branch norm through SLM; one work-group per row.
            const size_t s = rbar_split(*desc, decode);
            wgs.global = {desc->hc_count * s * gr_sg, std::max<size_t>(1, num_rows), 1};
            wgs.local = {desc->hc_count * s * gr_sg, 1, 1};
            push_num_rows(kd, num_rows);
        }};
    }

private:
    bool m_decode;
};

class GrDownProjGenerator : public GrGenerator {
public:
    explicit GrDownProjGenerator(GrTier tier, bool q = false, bool pd = false, bool fused_rbar = false)
        : GrGenerator("gr_read_pipeline", gr_tier_suffix(tier, true, q, pd) + (fused_rbar ? "_rbar" : "")),
          m_tier(tier),
          m_q(q),
          m_pd(pd),
          m_fused_rbar(fused_rbar) {}

protected:
    struct Geometry {
        bool share;           // compressed mid / wide tiers: the work-group dequantizes every weight slice once into SLM
        GrQShare qs;          // token / K subgroups of a shared work-group
        GrGemmTiling tiling;  // token tile and K split
        size_t tn;            // low-rank columns per subgroup
        bool gate;            // extra write-gate column tile
    };

    /// Every DOWN_PROJ except the work-group shared compressed one has the write-gate column tile. Compressed decode streams 4-8x
    /// fewer weight bytes per column tile, so 16-column tiles spread the work over more work-groups; with two token tiles (9-32
    /// rows) the extra write-gate tile would start a second wave of work-groups, so that case keeps 32 columns.
    static Geometry geometry(const RuntimeParams& params, GrTier tier, bool q) {
        const auto desc = params.typed_desc<gated_residual>();
        const bool share = q && !gr_decode_like(tier);
        const auto qs = gr_down_q_share(*desc, tier);
        const auto tiling =
            share ? GrGemmTiling{32, qs.ks, 1} : gr_down_tiling(*desc, params.get_device_info(), tier, q ? gr_weight_type(params) : GrWType::f16);
        const bool narrow = q && gr_decode_like(tier) && (tier != GrTier::decode || !desc->produce_write_gate);
        return {share, qs, tiling, narrow ? gr_dpas_n : gr_down_tn, desc->produce_write_gate && !share};
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        const auto g = geometry(params, m_tier, m_q);
        jit.make("GR_PIPELINE_STAGE", 1);
        jit.make("GR_LOWRANK", desc->lowrank);
        jit.make("GR_DOWN_TM", g.tiling.tm);
        jit.make("GR_DOWN_TN", g.tn);
        jit.make("GR_DOWN_KSPLIT", g.tiling.ksplit);
        jit.make("GR_PRODUCE_WRITE_GATE", g.gate ? 1 : 0);
        jit.make("GR_FUSED_RBAR", m_fused_rbar ? 1 : 0);
        // a WRITE_READ's DOWN_PROJ with the RBAR folded in also applies the WRITE (R' = R + S * Y) to its A tiles
        jit.make("GR_FUSED_WRITE", m_fused_rbar && gr_fused_write(params) ? 1 : 0);
        if (m_fused_rbar) {
            add_norm_constants(jit, *desc);
        }
        if (m_q) {
            const auto wtype = gr_weight_type(params);
            const size_t cd = desc->hc_count * desc->hidden_size;
            const size_t gs_down = gr_group_size(params, GrOp::ReadInputIdx::SCALE_DOWN, cd);
            const size_t gs_inject = g.gate ? gr_group_size(params, gr_read_layout(params).scale_inject, cd) : cd;
            add_wq_format_constants(jit, params);
            jit.make("GR_Q_SHARE", g.share ? 1 : 0);
            jit.make("GR_KPERM", !g.share && gr_decode_kperm(params) ? 1 : 0);
            if (g.share) {
                jit.make("GR_Q_ST", g.qs.st);
            }
            // per-channel 8-bit weights (also in the write-gate tile) fold their zero point and scale into the epilogue
            jit.make("GR_WQ_FOLD", !g.share && wtype == GrWType::u8 && gs_down == cd && gs_inject == cd ? 1 : 0);
            if (g.gate) {
                jit.make("GR_WI_GS32", gs_inject / gr_dpas_k_step);
            }
            const size_t kch = g.share ? gr_dpas_k_step : gr_wq_kch(wtype, cd / g.tiling.ksplit, cd, g.tiling.wq_bytes);
            add_wq_matrix_constants(jit, "GR_WD", wtype, kch, cd, gs_down);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using Idx = GrOp::ReadInputIdx;
        const auto layout = gr_read_layout(params);
        Arguments args;
        if (m_fused_rbar) {
            args.push_back(gr_input(Idx::RESIDUAL));
            if (gr_fused_write(params)) {
                push_fused_write_args(params, args);
            }
            args.push_back(gr_input(Idx::NORM_WEIGHT));
        }
        args.push_back(gr_scratch(GatedResidualInternalBufIdx::RBAR));
        args.push_back(m_pd ? gr_scratch(GatedResidualInternalBufIdx::WD_F16) : gr_input(Idx::W_DOWN));
        if (m_q) {
            args.push_back(gr_input(Idx::SCALE_DOWN));
            args.push_back(gr_zp_arg(layout, Idx::ZP_DOWN, Idx::SCALE_DOWN));
        }
        const bool gate = geometry(params, m_tier, m_q).gate;
        if (gate && m_q) {
            args.push_back(gr_input(layout.w_inject));
            args.push_back(gr_input(layout.scale_inject));
            args.push_back(gr_zp_arg(layout, layout.zp_inject, layout.scale_inject));
        } else if (gate) {
            args.push_back(m_pd ? gr_scratch(GatedResidualInternalBufIdx::WI_F16) : gr_input(layout.w_inject));
        }
        args.push_back(gr_scratch(GatedResidualInternalBufIdx::T_SCRATCH));
        if (gate) {
            args.push_back(gr_output(1));  // write gate S
        }
        args.push_back(gr_num_rows_arg());
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[tier = m_tier, q = m_q](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            const auto g = geometry(params, tier, q);
            const size_t col_tiles = (desc->lowrank / g.tn) + (g.gate ? 1 : 0);
            const size_t row_tiles = std::max<size_t>(1, gr_div_up(num_rows, g.tiling.tm));

            auto& wgs = kd.params.workGroups;
            if (g.share) {
                // one work-group = st token subgroups x ks K subgroups on one column tile
                wgs.global = {col_tiles * g.qs.st * g.qs.ks * gr_sg, gr_div_up(row_tiles, g.qs.st), 1};
                wgs.local = {g.qs.st * g.qs.ks * gr_sg, 1, 1};
            } else {
                // one work-group per (column tile, token tile); KSPLIT subgroups split the K reduction
                wgs.global = {col_tiles * g.tiling.ksplit * gr_sg, row_tiles, 1};
                wgs.local = {g.tiling.ksplit * gr_sg, 1, 1};
            }
            push_num_rows(kd, num_rows);
        }};
    }

private:
    GrTier m_tier;
    bool m_q;
    bool m_pd;
    bool m_fused_rbar;
};

const char* gr_gate_suffix(GrTier tier) {
    return tier == GrTier::mid ? "gate_mid" : "gate";
}

/// Write gate S = 2 * sigmoid(Rbar . W_inject^T / C) of a compressed READ above the decode regime: the f16 DOWN_PROJ kernel
/// restricted to its write-gate column tile, reading the Rbar scratch and the dequantized W_inject (the work-group shared
/// compressed DOWN_PROJ has no such tile; the decode one has).
class GrGateProjGenerator : public GrGenerator {
public:
    explicit GrGateProjGenerator(GrTier tier) : GrGenerator("gr_read_pipeline", gr_gate_suffix(tier)), m_tier(tier) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        const auto tiling = gr_down_tiling(*desc, params.get_device_info(), m_tier);
        jit.make("GR_PIPELINE_STAGE", 1);
        jit.make("GR_LOWRANK", desc->lowrank);
        jit.make("GR_DOWN_TM", tiling.tm);
        jit.make("GR_DOWN_TN", gr_dpas_n);
        jit.make("GR_DOWN_KSPLIT", tiling.ksplit);
        jit.make("GR_PRODUCE_WRITE_GATE", 1);
        jit.make("GR_GATE_ONLY", 1);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& /*params*/) const override {
        return {gr_scratch(GatedResidualInternalBufIdx::RBAR), gr_scratch(GatedResidualInternalBufIdx::WI_F16), gr_output(1), gr_num_rows_arg()};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[tier = m_tier](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            const auto tiling = gr_down_tiling(*desc, params.get_device_info(), tier);
            const size_t row_tiles = std::max<size_t>(1, gr_div_up(num_rows, tiling.tm));
            auto& wgs = kd.params.workGroups;
            wgs.global = {tiling.ksplit * gr_sg, row_tiles, 1};
            wgs.local = {tiling.ksplit * gr_sg, 1, 1};
            push_num_rows(kd, num_rows);
        }};
    }

private:
    GrTier m_tier;
};

class GrUpProjGenerator : public GrGenerator {
public:
    explicit GrUpProjGenerator(GrTier tier, bool q = false, bool pd = false)
        : GrGenerator("gr_read_pipeline", gr_tier_suffix(tier, false, q, pd)),
          m_tier(tier),
          m_q(q),
          m_pd(pd) {}

protected:
    struct Geometry {
        bool share;           // compressed wide tier: the work-group dequantizes every weight slice once into SLM
        bool bsplit;          // 4-bit K-permuted decode: one subgroup per branch over the whole low rank
        GrGemmTiling tiling;  // token tile and K split
    };

    static Geometry geometry(const RuntimeParams& params, GrTier tier, bool q) {
        const auto desc = params.typed_desc<gated_residual>();
        const bool share = q && !gr_decode_like(tier);
        const bool bsplit = q && gr_decode_like(tier) && gr_decode_kperm(params);
        GrGemmTiling tiling{16, 1, 1};
        if (!share) {
            tiling = bsplit ? GrGemmTiling{8, 1, 1} : gr_up_tiling(*desc, params.get_device_info(), tier, q ? gr_weight_type(params) : GrWType::f16);
        }
        return {share, bsplit, tiling};
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        const auto g = geometry(params, m_tier, m_q);
        jit.make("GR_PIPELINE_STAGE", 2);
        jit.make("GR_LOWRANK", desc->lowrank);
        jit.make("GR_UP_TM", g.tiling.tm);
        jit.make("GR_UP_KSPLIT", g.tiling.ksplit);
        jit.make("GR_UP_BSPLIT", g.bsplit ? 1 : 0);
        if (m_q) {
            const auto wtype = gr_weight_type(params);
            const size_t gs_up = gr_group_size(params, GrOp::ReadInputIdx::SCALE_UP, desc->lowrank);
            add_wq_format_constants(jit, params);
            jit.make("GR_Q_SHARE", g.share ? 1 : 0);
            jit.make("GR_KPERM", g.bsplit ? 1 : 0);
            if (g.share) {
                jit.make("GR_Q_ST", gr_up_q_st);
            }
            jit.make("GR_WQ_FOLD", !g.share && wtype == GrWType::u8 && gs_up == desc->lowrank ? 1 : 0);
            const size_t kch = g.share ? gr_dpas_k_step : gr_wq_kch(wtype, desc->lowrank / g.tiling.ksplit, desc->lowrank, gr_wq_up_load_bytes);
            add_wq_matrix_constants(jit, "GR_WU", wtype, kch, desc->lowrank, gs_up);
        }
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using Idx = GrOp::ReadInputIdx;
        Arguments args = {gr_scratch(GatedResidualInternalBufIdx::T_SCRATCH), m_pd ? gr_scratch(GatedResidualInternalBufIdx::WU_F16) : gr_input(Idx::W_UP)};
        if (m_q) {
            args.push_back(gr_input(Idx::SCALE_UP));
            args.push_back(gr_zp_arg(gr_read_layout(params), Idx::ZP_UP, Idx::SCALE_UP));
        }
        args.push_back(gr_scratch(GatedResidualInternalBufIdx::RBAR));
        args.push_back(gr_output(0));  // mixed
        args.push_back(gr_num_rows_arg());
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[tier = m_tier, q = m_q](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t num_rows = rows_of(params, *desc);
            const auto g = geometry(params, tier, q);
            const size_t col_tiles = desc->hidden_size / gr_dpas_n;
            const size_t row_tiles = std::max<size_t>(1, gr_div_up(num_rows, g.tiling.tm));

            auto& wgs = kd.params.workGroups;
            if (g.bsplit) {
                // one subgroup per branch
                wgs.global = {col_tiles * desc->hc_count * gr_sg, row_tiles, 1};
                wgs.local = {desc->hc_count * gr_sg, 1, 1};
            } else if (g.share) {
                wgs.global = {col_tiles * gr_up_q_st * gr_sg, gr_div_up(row_tiles, gr_up_q_st), 1};
                wgs.local = {gr_up_q_st * gr_sg, 1, 1};
            } else if (g.tiling.ksplit > 1) {
                wgs.global = {col_tiles * g.tiling.ksplit * gr_sg, row_tiles, 1};
                wgs.local = {g.tiling.ksplit * gr_sg, 1, 1};
            } else {
                // work-groups of lws_y token tiles reuse the same W_up columns from L1
                const size_t lws_y = std::min(g.tiling.lws_y, row_tiles);
                wgs.global = {col_tiles * gr_sg, gr_div_up(row_tiles, lws_y) * lws_y, 1};
                wgs.local = {gr_sg, lws_y, 1};
            }
            push_num_rows(kd, num_rows);
        }};
    }

private:
    GrTier m_tier;
    bool m_q;
    bool m_pd;
};

/// One-token DOWN_PROJ with RBAR (and a WRITE_READ's WRITE) folded in, see gr_gemv1. It takes the arguments of the fused-RBAR DOWN_PROJ,
/// but stores the inverse branch norms f32 [C] into the Rbar scratch instead of Rbar.
class GrDownGemv1Generator : public GrGenerator {
public:
    GrDownGemv1Generator() : GrGenerator("gr_read_pipeline", "down_q_gemv1", /*large_grf=*/false) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        jit.make("GR_PIPELINE_STAGE", 1);
        jit.make("GR_DOWN_GEMV1", 1);
        jit.make("GR_LOWRANK", desc->lowrank);
        jit.make("GR_G1_KS", desc->hc_count * desc->hidden_size / gr_g1_seg);
        jit.make("GR_G1_RPW", gr_g1_rpw);
        jit.make("GR_PRODUCE_WRITE_GATE", desc->produce_write_gate ? 1 : 0);
        jit.make("GR_FUSED_WRITE", gr_fused_write(params) ? 1 : 0);
        // the kernel takes per-channel 8-bit weights only (gr_gemv1) and rejects anything else at compile time
        const size_t cd = desc->hc_count * desc->hidden_size;
        const size_t gs_down = gr_group_size(params, GrOp::ReadInputIdx::SCALE_DOWN, cd);
        const size_t gs_inject = desc->produce_write_gate ? gr_group_size(params, gr_read_layout(params).scale_inject, cd) : cd;
        jit.make("GR_WQ_FOLD", gr_weight_type(params) == GrWType::u8 && gs_down == cd && gs_inject == cd ? 1 : 0);
        add_wq_format_constants(jit, params);
        add_norm_constants(jit, *desc);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using Idx = GrOp::ReadInputIdx;
        const auto desc = params.typed_desc<gated_residual>();
        const auto layout = gr_read_layout(params);
        Arguments args = {gr_input(Idx::RESIDUAL)};
        if (gr_fused_write(params)) {
            push_fused_write_args(params, args);
        }
        args.push_back(gr_input(Idx::NORM_WEIGHT));
        args.push_back(gr_scratch(GatedResidualInternalBufIdx::RBAR));
        args.push_back(gr_input(Idx::W_DOWN));
        args.push_back(gr_input(Idx::SCALE_DOWN));
        args.push_back(gr_zp_arg(layout, Idx::ZP_DOWN, Idx::SCALE_DOWN));
        if (desc->produce_write_gate) {
            args.push_back(gr_input(layout.w_inject));
            args.push_back(gr_input(layout.scale_inject));
            args.push_back(gr_zp_arg(layout, layout.zp_inject, layout.scale_inject));
        }
        args.push_back(gr_scratch(GatedResidualInternalBufIdx::T_SCRATCH));
        if (desc->produce_write_gate) {
            args.push_back(gr_output(1));  // write gate S
        }
        args.push_back(gr_num_rows_arg());
        return args;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t ks = desc->hc_count * desc->hidden_size / gr_g1_seg;
            const size_t rows = desc->lowrank + (desc->produce_write_gate ? desc->hc_count : 0);
            auto& wgs = kd.params.workGroups;
            wgs.global = {gr_div_up(rows, gr_g1_rpw) * ks * gr_sg, 1, 1};
            wgs.local = {ks * gr_sg, 1, 1};
            push_num_rows(kd, rows_of(params, *desc));
        }};
    }
};

/// One-token UP_PROJ after GrDownGemv1Generator: normalizes R from the inverse norms in the Rbar scratch.
class GrUpGemv1Generator : public GrGenerator {
public:
    GrUpGemv1Generator() : GrGenerator("gr_read_pipeline", "up_q_gemv1", /*large_grf=*/false) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const size_t lr = params.typed_desc<gated_residual>()->lowrank;
        jit.make("GR_PIPELINE_STAGE", 2);
        jit.make("GR_UP_GEMV1", 1);
        jit.make("GR_LOWRANK", lr);
        jit.make("GR_U1_DPS", gr_u1_dps);
        // the kernel takes per-channel 8-bit weights only (gr_gemv1) and rejects anything else at compile time
        jit.make("GR_WQ_FOLD", gr_weight_type(params) == GrWType::u8 && gr_group_size(params, GrOp::ReadInputIdx::SCALE_UP, lr) == lr ? 1 : 0);
        add_wq_format_constants(jit, params);
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using Idx = GrOp::ReadInputIdx;
        return {gr_scratch(GatedResidualInternalBufIdx::T_SCRATCH),
                gr_input(Idx::W_UP),
                gr_input(Idx::SCALE_UP),
                gr_zp_arg(gr_read_layout(params), Idx::ZP_UP, Idx::SCALE_UP),
                gr_scratch(GatedResidualInternalBufIdx::RBAR),
                gr_residual_arg(*params.typed_desc<gated_residual>()),
                gr_input(Idx::NORM_WEIGHT),
                gr_output(0),  // mixed
                gr_num_rows_arg()};
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            if (params.is_dynamic()) {
                return;
            }
            const auto desc = params.typed_desc<gated_residual>();
            const size_t sgs = desc->hidden_size / gr_u1_dps;
            auto& wgs = kd.params.workGroups;
            wgs.global = {sgs * gr_sg, 1, 1};
            // 8 subgroups divide the D / DPS ones, since D % 256 == 0 (gr_gemv1)
            wgs.local = {8 * gr_sg, 1, 1};
            push_num_rows(kd, rows_of(params, *desc));
        }};
    }
};

// ---------------------------------------------------------------------------
// Weight dequantization into an f16 scratch matrix (see gr_pd_min_rows)
// ---------------------------------------------------------------------------
class GrDequantGenerator : public GrGenerator {
public:
    /// `packed`: 0 = row-major; 1 = W_down K32 tile layout; 2 = W_up (dt, branch, K32) tile layout for gr_read_dpas_pd.
    explicit GrDequantGenerator(bool down, int packed = 0)
        : GrGenerator("gr_common", suffix(down, packed), /*large_grf=*/false),
          m_down(down),
          m_packed(packed) {}

protected:
    static const char* suffix(bool down, int packed) {
        if (packed == 1) {
            return "down_pk";
        }
        if (packed == 2) {
            return "up_pk";
        }
        return down ? "down" : "up";
    }

    /// W_down [L, C*D] or W_up [C*D, L] as [N, K], and the K values one lane converts per work-item
    struct Geometry {
        size_t n;
        size_t k;
        size_t kch;
    };

    static Geometry geometry(const RuntimeParams& params, bool down) {
        const auto desc = params.typed_desc<gated_residual>();
        const size_t cd = desc->hc_count * desc->hidden_size;
        const size_t k = down ? cd : desc->lowrank;
        return {down ? desc->lowrank : cd, k, gr_wq_kch(gr_weight_type(params), k, k, 64)};
    }

    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto g = geometry(params, m_down);
        jit.make("GR_DEQUANT_WEIGHTS", 1);
        jit.make("GR_DQ_PACKED", m_packed);
        add_wq_format_constants(jit, params);
        jit.make("GR_DQ_N", g.n);
        jit.make("GR_DQ_K", g.k);
        const size_t scale_idx = m_down ? GrOp::ReadInputIdx::SCALE_DOWN : GrOp::ReadInputIdx::SCALE_UP;
        add_wq_matrix_constants(jit, "GR_DQ", gr_weight_type(params), g.kch, g.k, gr_group_size(params, scale_idx, g.k));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using Idx = GrOp::ReadInputIdx;
        const size_t scale_idx = m_down ? Idx::SCALE_DOWN : Idx::SCALE_UP;
        return {
            gr_input(m_down ? Idx::W_DOWN : Idx::W_UP),
            gr_input(scale_idx),
            gr_zp_arg(gr_read_layout(params), m_down ? Idx::ZP_DOWN : Idx::ZP_UP, scale_idx),
            gr_scratch(m_down ? GatedResidualInternalBufIdx::WD_F16 : GatedResidualInternalBufIdx::WU_F16),
        };
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[down = m_down](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            // one subgroup per 16 rows x kch columns; pack up to 16 subgroups per work-group
            const auto g = geometry(params, down);
            const size_t n_tiles = g.n / 16;
            const size_t lws_tiles = largest_divisor_up_to(n_tiles, 16);
            auto& wgs = kd.params.workGroups;
            wgs.global = {n_tiles * gr_sg, g.k / g.kch, 1};
            wgs.local = {lws_tiles * gr_sg, 1, 1};
        }};
    }

private:
    bool m_down;
    int m_packed;
};

/// Dequantizes the compressed W_inject into the f16 scratch matrix WI_F16, see gr_common.cl.
class GrDequantInjectGenerator : public GrGenerator {
public:
    GrDequantInjectGenerator() : GrGenerator("gr_common", "inject", /*large_grf=*/false) {}

protected:
    [[nodiscard]] JitConstants get_jit_constants(const RuntimeParams& params) const override {
        auto jit = GrGenerator::get_jit_constants(params);
        const auto desc = params.typed_desc<gated_residual>();
        const size_t k = desc->hc_count * desc->hidden_size;
        jit.make("GR_DEQUANT_INJECT", 1);
        add_wq_format_constants(jit, params);
        jit.make("GR_DQ_N", desc->hc_count);
        jit.make("GR_DQ_K", k);
        jit.make("GR_DQ_GS", gr_group_size(params, gr_read_layout(params).scale_inject, k));
        return jit;
    }

    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        const auto layout = gr_read_layout(params);
        return {
            gr_input(layout.w_inject),
            gr_input(layout.scale_inject),
            gr_zp_arg(layout, layout.zp_inject, layout.scale_inject),
            gr_scratch(GatedResidualInternalBufIdx::WI_F16),
        };
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            // one work-item per element of W_inject [C, C*D]
            const auto desc = params.typed_desc<gated_residual>();
            const size_t total = desc->hc_count * desc->hc_count * desc->hidden_size;
            auto& wgs = kd.params.workGroups;
            wgs.global = {total, 1, 1};
            wgs.local = {largest_divisor_up_to(total, 256), 1, 1};
        }};
    }
};

class GatedResidualImpl : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(ov::intel_gpu::ocl::GatedResidualImpl)

    Stage::Ptr gr_read = make_stage<GrReadGenerator>(false);
    Stage::Ptr gr_read_decode = make_stage<GrReadGenerator>(true);
    Stage::Ptr gr_write = make_stage<GrWriteGenerator>();
    Stage::Ptr gr_rbar = make_stage<GrRbarGenerator>();
    Stage::Ptr gr_rbar_decode = make_stage<GrRbarGenerator>(true);
    Stage::Ptr gr_down_proj = make_stage<GrDownProjGenerator>(GrTier::wide);
    Stage::Ptr gr_down_proj_mid = make_stage<GrDownProjGenerator>(GrTier::mid);
    Stage::Ptr gr_down_proj_decode = make_stage<GrDownProjGenerator>(GrTier::decode);
    Stage::Ptr gr_up_proj = make_stage<GrUpProjGenerator>(GrTier::wide);
    Stage::Ptr gr_up_proj_decode = make_stage<GrUpProjGenerator>(GrTier::decode);
    Stage::Ptr gr_read_dpas = make_stage<GrReadDpasGenerator>();
    // compressed weights (same kernel files as f16, selected by GR_W_TYPE)
    Stage::Ptr gr_down_proj_q = make_stage<GrDownProjGenerator>(GrTier::wide, true);
    Stage::Ptr gr_down_proj_q_mid = make_stage<GrDownProjGenerator>(GrTier::mid, true);
    Stage::Ptr gr_down_proj_q_decode = make_stage<GrDownProjGenerator>(GrTier::decode, true);
    Stage::Ptr gr_down_proj_q_gemv = make_stage<GrDownProjGenerator>(GrTier::gemv, true);
    Stage::Ptr gr_down_proj_q_gemv_rbar = make_stage<GrDownProjGenerator>(GrTier::gemv, true, false, true);
    Stage::Ptr gr_up_proj_q = make_stage<GrUpProjGenerator>(GrTier::wide, true);
    Stage::Ptr gr_up_proj_q_decode = make_stage<GrUpProjGenerator>(GrTier::decode, true);
    Stage::Ptr gr_read_dpas_q = make_stage<GrReadDpasGenerator>(true);
    Stage::Ptr gr_down_proj_gemv1 = make_stage<GrDownGemv1Generator>();
    Stage::Ptr gr_up_proj_gemv1 = make_stage<GrUpGemv1Generator>();
    // compressed weights dequantized into f16 scratch by gr_dq_*, then the f16 kernels on the scratch (see gr_pd_min_rows)
    Stage::Ptr gr_dq_down = make_stage<GrDequantGenerator>(true, 0);
    Stage::Ptr gr_dq_down_packed = make_stage<GrDequantGenerator>(true, 1);  // for gr_read_dpas_pd
    Stage::Ptr gr_dq_up = make_stage<GrDequantGenerator>(false, 0);
    Stage::Ptr gr_dq_up_packed = make_stage<GrDequantGenerator>(false, 2);  // for gr_read_dpas_pd
    Stage::Ptr gr_down_proj_pd = make_stage<GrDownProjGenerator>(GrTier::wide, false, true);
    Stage::Ptr gr_down_proj_pd_mid = make_stage<GrDownProjGenerator>(GrTier::mid, false, true);
    Stage::Ptr gr_down_proj_pd_decode = make_stage<GrDownProjGenerator>(GrTier::decode, false, true);
    Stage::Ptr gr_up_proj_pd = make_stage<GrUpProjGenerator>(GrTier::wide, false, true);
    Stage::Ptr gr_up_proj_pd_decode = make_stage<GrUpProjGenerator>(GrTier::decode, false, true);
    Stage::Ptr gr_read_dpas_pd = make_stage<GrReadDpasGenerator>(false, true);
    // write gate of a compressed READ above the decode regime: W_inject dequantized into f16 scratch, then the f16 gate-only
    // kernel on the Rbar scratch (the decode DOWN_PROJ has the write-gate tile itself)
    Stage::Ptr gr_dq_inject = make_stage<GrDequantInjectGenerator>();
    Stage::Ptr gr_gate_mid = make_stage<GrGateProjGenerator>(GrTier::mid);
    Stage::Ptr gr_gate_wide = make_stage<GrGateProjGenerator>(GrTier::wide);

    GatedResidualImpl() : PrimitiveImplOCL(GatedResidualImplementationManager::get_type_info_static()) {}
    GatedResidualImpl(const program_node& /*node*/, const RuntimeParams& params) : GatedResidualImpl() {
        // a dynamic shape builds the stages of every row count
        const auto rows_list = params.is_dynamic() ? gr_routing_rows(params) : std::vector<size_t>{rows_of(params, *params.typed_desc<gated_residual>())};
        for (const size_t rows : rows_list) {
            for (auto* stage : stages_for(params, rows)) {
                if (!has_stage(*stage)) {
                    add_stage(*stage, params);
                    OPENVINO_ASSERT(has_stage(*stage), "[GPU][OCL] gated_residual: can't build a kernel for ", rows, " rows");
                }
            }
        }
    }

    /// The stages one call over `rows` token rows dispatches, in order: the scratch buffers are produced and consumed in it.
    std::vector<Stage::Ptr*> stages_for(const RuntimeParams& params, size_t rows) {
        const auto desc = params.typed_desc<gated_residual>();
        if (desc->mode == gated_residual::Mode::WRITE) {
            return {&gr_write};
        }
        auto stages = read_stages_for(params, rows);
        if (desc->mode == gated_residual::Mode::WRITE_READ && !read_applies_write(params, rows)) {
            // R' = R + S_prev * Y is what the READ stages read
            stages.insert(stages.begin(), &gr_write);
        }
        return stages;
    }

    /// Whether the READ stages apply a WRITE_READ's WRITE themselves: the decode DOWN_PROJs that fold RBAR in,
    /// or the single-kernel gr_read_dpas path (GR_RD_FUSED_WRITE).
    static bool read_applies_write(const RuntimeParams& params, size_t rows) {
        if (!can_use_dpas_gr_read(params)) {
            return false;
        }
        const auto p = read_plan(params, rows);
        return gr_gemv1(params, rows) || gr_fused_rbar(params, p) || p.single;
    }

    std::vector<Stage::Ptr*> read_stages_for(const RuntimeParams& params, size_t rows) {
        if (!can_use_dpas_gr_read(params)) {
            return {rows <= gr_decode_rows ? &gr_read_decode : &gr_read};
        }
        if (gr_gemv1(params, rows)) {
            return {&gr_down_proj_gemv1, &gr_up_proj_gemv1};
        }
        const auto p = read_plan(params, rows);
        std::vector<Stage::Ptr*> stages;
        if (p.pd) {
            // the single kernel reads W_down and W_up in packed K32 tile layouts; the pipeline reads row-major
            stages.push_back(p.single ? &gr_dq_down_packed : &gr_dq_down);
            stages.push_back(p.single ? &gr_dq_up_packed : &gr_dq_up);
        }
        if (p.dq_inject) {
            stages.push_back(&gr_dq_inject);
        }
        if (p.single) {
            stages.push_back(read_dpas_stage(p.q, p.pd));
            return stages;
        }
        if (gr_fused_rbar(params, p)) {
            stages.push_back(&gr_down_proj_q_gemv_rbar);
            stages.push_back(&up_stage(gr_up_tier(rows), p.q, p.pd));
            return stages;
        }
        stages.push_back(&rbar_stage(rows));
        if (p.gate_dispatch) {
            stages.push_back(&gate_stage(p.tier));
        }
        stages.push_back(&down_stage(p.tier, p.q, p.pd));
        stages.push_back(&up_stage(gr_up_tier(rows), p.q, p.pd));
        return stages;
    }

    Stage::Ptr* read_dpas_stage(bool q, bool pd) {
        if (pd) {
            return &gr_read_dpas_pd;
        }
        return q ? &gr_read_dpas_q : &gr_read_dpas;
    }

    Stage::Ptr& rbar_stage(size_t rows) {
        return rows <= gr_decode_rows ? gr_rbar_decode : gr_rbar;
    }

    Stage::Ptr& down_stage(GrTier tier, bool q, bool pd) {
        if (pd) {
            if (gr_decode_like(tier)) {
                return gr_down_proj_pd_decode;
            }
            return tier == GrTier::mid ? gr_down_proj_pd_mid : gr_down_proj_pd;
        }
        if (q) {
            if (tier == GrTier::gemv) {
                return gr_down_proj_q_gemv;
            }
            if (tier == GrTier::decode) {
                return gr_down_proj_q_decode;
            }
            return tier == GrTier::mid ? gr_down_proj_q_mid : gr_down_proj_q;
        }
        if (gr_decode_like(tier)) {
            return gr_down_proj_decode;
        }
        return tier == GrTier::mid ? gr_down_proj_mid : gr_down_proj;
    }

    Stage::Ptr& up_stage(GrTier tier, bool q, bool pd) {
        if (pd) {
            return tier == GrTier::decode ? gr_up_proj_pd_decode : gr_up_proj_pd;
        }
        if (q) {
            return tier == GrTier::decode ? gr_up_proj_q_decode : gr_up_proj_q;
        }
        return tier == GrTier::decode ? gr_up_proj_decode : gr_up_proj;
    }

    Stage::Ptr& gate_stage(GrTier tier) {
        return tier == GrTier::mid ? gr_gate_mid : gr_gate_wide;
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        return make_deep_copy<GatedResidualImpl>(this);
    }

    // A dynamic impl holds every stage; the row count picks the ones to run.
    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const kernel_impl_params& params) const override {
        const size_t rows = rows_of(params, *params.typed_desc<gated_residual>());
        // stages_for only reads the identities of the stage members
        const auto stages = const_cast<GatedResidualImpl*>(this)->stages_for(params, rows);
        std::vector<size_t> order;
        for (const auto* stage : stages) {
            const auto it = std::find(_stages.begin(), _stages.end(), stage->get());
            OPENVINO_ASSERT(it != _stages.end() && has_stage(*stage), "[GPU][OCL] gated_residual: a stage for ", rows, " rows was not built");
            order.push_back(static_cast<size_t>(it - _stages.begin()));
        }
        return order;
    }

    // Scratch buffers of the static dpas READ. Their indices are fixed (the dynamic impl's kernels bind them before the row count is
    // known), so a buffer the plan does not use is a 1-element placeholder.
    [[nodiscard]] std::vector<BufferDescriptor> get_internal_buffer_descs(const kernel_impl_params& params) const override {
        const auto desc = params.typed_desc<gated_residual>();
        if (params.is_dynamic() || desc->mode == gated_residual::Mode::WRITE || !can_use_dpas_gr_read(params)) {
            return {};
        }
        const size_t cd = desc->hc_count * desc->hidden_size;
        const size_t rows = rows_of(params, *desc);
        const auto p = read_plan(params, rows);
        const auto f16_buffer = [](bool used, size_t count) {
            return BufferDescriptor{used ? std::max<size_t>(1, count) : 1, ov::element::f16};
        };
        return {
            f16_buffer(!p.single, rows * cd),             // RBAR
            f16_buffer(!p.single, rows * desc->lowrank),  // T_SCRATCH
            f16_buffer(p.pd, desc->lowrank * cd),         // WD_F16
            f16_buffer(p.pd, cd * desc->lowrank),         // WU_F16
            f16_buffer(p.dq_inject, desc->hc_count * cd),
        };  // WI_F16
    }
};

}  // namespace

bool GatedResidualImplementationManager::validate_impl(const cldnn::program_node& node) const {
    OPENVINO_ASSERT(node.is_type<cldnn::gated_residual>());

    if (node.has_fused_primitives()) {
        return false;
    }

    const auto& info = node.get_program().get_engine().get_device_info();
    if (!caps::is_device_supported(info)) {
        return false;
    }

    const auto desc = node.as<cldnn::gated_residual>().get_primitive();
    const bool systolic = caps::uses_dpas_kernels(info, node.get_program().get_config());
    if (!caps::is_geometry_supported(desc->mode, desc->hc_count, desc->hidden_size, desc->lowrank, systolic)) {
        return false;
    }

    // The kernels index dense rows from JIT constants, so padded layouts are not supported.
    const auto is_bfyx = [](const cldnn::layout& l, ov::element::Type type) {
        return l.format == cldnn::format::bfyx && l.data_type == type && l.data_padding == cldnn::padding();
    };
    for (size_t i = 0; i < node.get_outputs_count(); i++) {
        if (!is_bfyx(node.get_output_layout(i), ov::element::f16)) {
            return false;
        }
    }

    const size_t input_count = node.get_dependencies().size();
    if (desc->mode == cldnn::gated_residual::Mode::WRITE_READ && input_count <= GrOp::write_read_extra_inputs) {
        return false;
    }
    const size_t read_inputs = GrOp::read_input_count(desc->mode, input_count);
    std::optional<GrOp::ReadLayout> layout;
    if (desc->mode != cldnn::gated_residual::Mode::WRITE) {
        layout = GrOp::read_layout(read_inputs, desc->produce_write_gate);
        if (!layout) {
            return false;
        }
    }
    if (!layout || !layout->compressed) {
        for (size_t i = 0; i < input_count; i++) {
            if (!is_bfyx(node.get_input_layout(i), ov::element::f16)) {
                return false;
            }
        }
        return true;
    }

    // Compressed READ (dpas kernels and the scalar gr_read.cl): i4 / u4 / i8 / u8 W_down / W_up (and W_inject) with
    // static f16 [G, N] scales and optional zero points of the weight type.
    using Idx = GrOp::ReadInputIdx;
    const ov::element::Type wt = node.get_input_layout(Idx::W_DOWN).data_type;
    if (!GrOp::is_compressed_weight_type(wt)) {
        return false;
    }
    for (size_t i = 0; i < input_count; i++) {
        // Y and the write gate of a WRITE_READ node follow the READ inputs
        const bool f16_input = i >= read_inputs || i == Idx::RESIDUAL || i == Idx::NORM_WEIGHT || i == Idx::SCALE_DOWN || i == Idx::SCALE_UP ||
                               (desc->produce_write_gate && i == layout->scale_inject);
        if (!is_bfyx(node.get_input_layout(i), f16_input ? ov::element::f16 : wt)) {
            return false;
        }
    }
    const auto& sd = node.get_input_layout(Idx::SCALE_DOWN);
    const auto& su = node.get_input_layout(Idx::SCALE_UP);
    if (sd.is_dynamic() || su.is_dynamic() || sd.get_partial_shape().size() != 2 || su.get_partial_shape().size() != 2) {
        return false;
    }
    const size_t cd = desc->hc_count * desc->hidden_size;
    const size_t bits = wt.bitwidth();
    if (sd.get_shape()[1] != desc->lowrank || su.get_shape()[1] != cd || !caps::is_matrix_compression_supported(bits, desc->lowrank, cd, sd.get_shape()[0]) ||
        !caps::is_matrix_compression_supported(bits, cd, desc->lowrank, su.get_shape()[0])) {
        return false;
    }
    if (desc->produce_write_gate) {
        const auto& wi = node.get_input_layout(layout->w_inject);
        const auto& si = node.get_input_layout(layout->scale_inject);
        if (wi.is_dynamic() || si.is_dynamic() || wi.get_partial_shape().size() != 2 || si.get_partial_shape().size() != 2 ||
            wi.get_shape()[0] != desc->hc_count || wi.get_shape()[1] != cd || si.get_shape()[1] != desc->hc_count ||
            !caps::is_row_compression_supported(bits, cd, si.get_shape()[0])) {
            return false;
        }
    }
    return true;
}

std::unique_ptr<cldnn::primitive_impl> GatedResidualImplementationManager::create_impl(const cldnn::program_node& node,
                                                                                       const cldnn::kernel_impl_params& params) const {
    OPENVINO_ASSERT(node.is_type<cldnn::gated_residual>());
    return std::make_unique<GatedResidualImpl>(node, params);
}

}  // namespace ov::intel_gpu::ocl

BIND_BINARY_BUFFER_WITH_TYPE(ov::intel_gpu::ocl::GatedResidualImpl)
