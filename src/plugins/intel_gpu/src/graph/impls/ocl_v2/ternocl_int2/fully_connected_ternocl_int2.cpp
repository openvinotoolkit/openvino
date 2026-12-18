// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_ternocl_int2.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include "fully_connected_inst.h"
#include "impls/ocl_v2/primitive_ocl_base.hpp"
#include "impls/ocl_v2/utils/kernel_generator.hpp"
#include "intel_gpu/runtime/debug_configuration.hpp"
#include "intel_gpu/runtime/memory.hpp"
#include "primitive_inst.h"
#include "registry/registry.hpp"
#include "ternocl_int2_dpas_prefill.hpp"
#include "ternocl_int2_kernels.inc"  // generated from TERNOCL_ROOT (CMakeLists.txt)

namespace cldnn {
namespace ocl {

namespace {

using ov::intel_gpu::ArgumentDescriptor;
using ov::intel_gpu::Arguments;
using ov::intel_gpu::DispatchDataFunc;
using ov::intel_gpu::ImplRuntimeParams;
using ov::intel_gpu::KernelData;
using ov::intel_gpu::KernelLanguage;
using ov::intel_gpu::KernelString;
using ov::intel_gpu::RuntimeParams;
using ov::intel_gpu::ScalarDescriptor;
using ov::intel_gpu::WorkGroupSizes;
using ov::intel_gpu::ocl::KernelGenerator;
using ov::intel_gpu::ocl::PrimitiveImplOCL;
using ov::intel_gpu::ocl::Stage;

// ---------------------------------------------------------------------------
// Launch classes by M. The GEMV classes run SGM = 1, 2, 4 or 8 rows per sub-group.
// The M-tiled GEMM classes pick their tiles per band of M.
enum class LaunchClass : uint8_t {
    gemv_m1,      // M = 1
    gemv_m2,      // M = 2
    gemv_m4,      // M <= 4
    gemv_m8,      // M <= 8
    tiled_m16,    // M <= 16
    tiled_m32,    // M <= 32
    tiled_m63,    // M < 64
    tiled_large,  // M >= 64
};
constexpr size_t kLaunchClasses = static_cast<size_t>(LaunchClass::tiled_large) + 1;
constexpr size_t kGemvClasses = static_cast<size_t>(LaunchClass::tiled_m16);
constexpr size_t kTiledClasses = kLaunchClasses - kGemvClasses;

constexpr size_t class_index(LaunchClass cls) {
    return static_cast<size_t>(cls);
}

LaunchClass class_at(size_t index) {
    OPENVINO_ASSERT(index < kLaunchClasses, "[GPU] ternocl int2: index ", index, " is not a valid launch class");
    return static_cast<LaunchClass>(index);
}

constexpr bool is_gemv(LaunchClass cls) {
    return class_index(cls) < kGemvClasses;
}

// Sub-group rows (SGM) of a GEMV class.
size_t gemv_rows(LaunchClass cls) {
    OPENVINO_ASSERT(is_gemv(cls), "[GPU] ternocl int2: launch class ", class_index(cls), " is not a GEMV class");
    return size_t{1} << class_index(cls);
}

// Index of an M-tiled class in the per-band tile tables: 0 for M <= 16 up to kTiledClasses - 1 for M >= 64.
size_t tiled_band(LaunchClass cls) {
    OPENVINO_ASSERT(!is_gemv(cls) && class_index(cls) < kLaunchClasses, "[GPU] ternocl int2: launch class ", class_index(cls), " is not an M-tiled class");
    return class_index(cls) - kGemvClasses;
}

LaunchClass launch_class(size_t M) {
    if (M <= 1) {
        return LaunchClass::gemv_m1;
    }
    if (M == 2) {
        return LaunchClass::gemv_m2;
    }
    if (M <= 4) {
        return LaunchClass::gemv_m4;
    }
    if (M <= 8) {
        return LaunchClass::gemv_m8;
    }
    if (M <= 16) {
        return LaunchClass::tiled_m16;
    }
    if (M <= 32) {
        return LaunchClass::tiled_m32;
    }
    return M < 64 ? LaunchClass::tiled_m63 : LaunchClass::tiled_large;
}

// ---------------------------------------------------------------------------
// Tile selection. GEMV (M <= 8): sub-group rows SGM, work-group width WGN
// (16 per sub-group), local k-slicing LS, loads issued ahead U. M-tiled GEMM
// (M > 8): sub-group tile MT_M x MT_N, work-group WG_M x WG_N sub-groups.
// Tuned with TernOCL's bench.sh (>= 2 GiB rotating weights, median of 3).
struct GemvTile {
    int wgn, ls, u;
};
struct MtTile {
    int mt_m, mt_n, wg_m, wg_n;
};

GemvTile gemv_tile(size_t K, size_t N, bool integrated) {
    struct Entry {
        size_t k, n;
        GemvTile t;
    };
    // Arc Pro B70, M = 1 (TernOCL int2_fp16_upcvt default_tiles).
    static const Entry discrete[] = {
        {4096, 6144, {16, 4, 1}},    // 8B qkv
        {4096, 4096, {32, 8, 1}},    // 8B o_proj
        {4096, 24576, {64, 1, 1}},   // 8B gate_up (merged)
        {12288, 4096, {32, 8, 1}},   // 8B down
        {4096, 151680, {32, 1, 1}},  // 8B lm_head
        {5120, 34816, {32, 8, 1}},   // 27B gate_up (merged)
        {17408, 5120, {16, 6, 1}},   // 27B down
        {5120, 16384, {32, 2, 1}},   // 27B in_proj_qkvz
        {6144, 5120, {16, 6, 1}},    // 27B out_proj / o_proj
        {5120, 14336, {32, 2, 1}},   // 27B qkv
        {5120, 248320, {16, 1, 1}},  // 27B lm_head
        // Bonsai 1.7B (also CAT-Q 1.7B): qkv, o_proj, gate_up, down, lm_head
        {2048, 4096, {32, 8, 1}},
        {2048, 2048, {32, 8, 1}},
        {2048, 12288, {16, 2, 1}},
        {6144, 2048, {16, 8, 1}},
        {2048, 151680, {32, 1, 1}},
        // Bonsai 4B
        {2560, 6144, {32, 4, 1}},
        {4096, 2560, {32, 8, 1}},
        {2560, 19456, {64, 1, 1}},
        {9728, 2560, {32, 8, 1}},
        {2560, 151680, {32, 1, 1}},
        // CAT-Q (Qwen3) 32B: gate_up, down, qkv, o_proj
        {5120, 51200, {16, 1, 1}},
        {25600, 5120, {16, 6, 1}},
        {5120, 10240, {16, 8, 1}},
        {8192, 5120, {32, 6, 1}},
        // Bonsai 2 2B / 4B / 9B, where they differ from the Bonsai 1 shapes above
        {2048, 5120, {32, 6, 1}},    // 2B qkv
        {2560, 18432, {128, 1, 1}},  // 4B gate_up (merged)
        {9216, 2560, {32, 8, 1}},    // 4B down
        {4096, 248320, {16, 1, 1}},  // 9B lm_head
    };
    // Arc 140V (Lunar Lake), M = 1, paced sweep (select decode).
    static const Entry igpu[] = {
        {5120, 34816, {16, 2, 1}},
        {17408, 5120, {128, 1, 1}},
        {5120, 16384, {16, 1, 2}},
        {6144, 5120, {64, 1, 1}},
        {5120, 14336, {16, 1, 1}},
        {5120, 248320, {32, 2, 2}},
        // Bonsai 1.7B / 4B / 8B, CAT-Q 32B (host on the E-cores)
        {2048, 4096, {32, 2, 1}},
        {2048, 2048, {16, 4, 1}},
        {2048, 12288, {16, 1, 1}},
        {6144, 2048, {32, 4, 1}},
        {2048, 151680, {32, 4, 1}},
        {2560, 6144, {16, 1, 1}},
        {4096, 2560, {32, 6, 1}},
        {2560, 19456, {16, 2, 1}},
        {9728, 2560, {32, 2, 2}},
        {2560, 151680, {32, 4, 1}},
        {4096, 6144, {64, 1, 1}},
        {4096, 4096, {32, 2, 1}},
        {4096, 24576, {16, 2, 1}},
        {12288, 4096, {32, 2, 1}},
        {4096, 151680, {16, 1, 1}},
        {5120, 10240, {16, 4, 1}},
        {8192, 5120, {64, 1, 1}},
        {5120, 51200, {16, 2, 1}},
        {25600, 5120, {32, 1, 1}},
        // Bonsai 2 2B / 4B / 9B. Shapes with an Arc Pro B70 entry are listed even where the default wins, so that entry does not apply.
        {2048, 8192, {16, 1, 1}},
        {2048, 5120, {16, 1, 1}},
        {2560, 10240, {16, 4, 1}},
        {2560, 18432, {32, 2, 1}},
        {9216, 2560, {32, 6, 1}},
        {4096, 248320, {32, 2, 1}},
    };
    if (integrated) {
        for (const auto& e : igpu) {
            if (e.k == K && e.n == N) {
                return e.t;
            }
        }
    }
    for (const auto& e : discrete) {
        if (e.k == K && e.n == N) {
            return e.t;
        }
    }
    return N <= 8192 ? GemvTile{32, 4, 1} : GemvTile{32, 2, 1};
}

MtTile mt_tile(size_t K, size_t N, LaunchClass cls, bool integrated) {
    if (cls != LaunchClass::tiled_large) {
        // Sweep at M = 12 / 20 / 32 / 48 over the 27B shapes; the winners group
        // by output width (narrow N <= 8192, head N >= 65536).
        using Bands = std::array<MtTile, kTiledClasses - 1>;
        const size_t band = tiled_band(cls);
        static const Bands narrow = {{{16, 16, 2, 2}, {32, 16, 2, 4}, {32, 16, 1, 4}}};  // Arc Pro B70
        static const Bands wide = {{{16, 16, 1, 8}, {32, 16, 1, 4}, {64, 16, 1, 8}}};
        static const Bands head = {{{16, 16, 1, 4}, {64, 32, 1, 8}, {64, 32, 1, 8}}};
        static const Bands i_narrow = {{{16, 32, 1, 4}, {32, 32, 1, 8}, {64, 32, 1, 8}}};  // Arc 140V
        static const Bands i_wide = {{{16, 16, 1, 8}, {64, 32, 1, 4}, {64, 32, 1, 4}}};
        static const Bands i_head = {{{16, 16, 1, 4}, {32, 16, 1, 8}, {64, 32, 1, 4}}};
        if (integrated) {
            if (N <= 8192) {
                return i_narrow.at(band);
            }
            if (N >= 65536) {
                return i_head.at(band);
            }
            return i_wide.at(band);
        }
        if (N <= 8192) {
            return narrow.at(band);
        }
        if (N >= 65536) {
            return head.at(band);
        }
        return wide.at(band);
    }
    struct Entry {
        size_t k, n;
        MtTile t;
    };
    // Arc Pro B70, M = 1024 (TernOCL int2_fp16_upcvt README).
    static const Entry table[] = {
        {4096, 6144, {64, 32, 4, 4}},
        {4096, 4096, {64, 16, 2, 4}},
        {4096, 24576, {64, 16, 2, 2}},
        {12288, 4096, {64, 32, 4, 2}},
        {4096, 151680, {64, 32, 4, 4}},
        {5120, 34816, {64, 32, 4, 4}},
        {17408, 5120, {32, 32, 1, 8}},
        {5120, 16384, {64, 16, 2, 2}},
        {6144, 5120, {64, 16, 1, 8}},
        {5120, 14336, {64, 32, 4, 4}},
        {5120, 248320, {64, 32, 4, 4}},
        // Bonsai 2 4B
        {4096, 2560, {32, 16, 2, 2}},  // 4B out_proj / o_proj
        {9216, 2560, {32, 16, 1, 4}},  // 4B down
    };
    // Arc 140V (Lunar Lake), M = 512.
    static const Entry igpu[] = {
        {5120, 34816, {128, 16, 2, 2}},
        {17408, 5120, {64, 32, 4, 2}},
        {5120, 16384, {128, 16, 2, 4}},
        {6144, 5120, {128, 16, 2, 4}},
        {5120, 14336, {128, 16, 2, 4}},
        {5120, 248320, {128, 16, 2, 2}},
        // Bonsai 2 2B / 4B / 9B, also used by Bonsai 8B (same gate_up, down and o_proj shapes as 9B)
        {2048, 12288, {64, 16, 2, 4}},
        {2048, 8192, {32, 16, 1, 4}},
        {2048, 5120, {32, 16, 1, 4}},
        {2048, 2048, {32, 16, 2, 2}},
        {6144, 2048, {32, 16, 1, 4}},
        {2560, 10240, {64, 16, 1, 4}},
        {2560, 12288, {64, 16, 2, 4}},
        {2560, 18432, {64, 16, 2, 4}},
        {4096, 2560, {64, 16, 1, 4}},
        {9216, 2560, {64, 16, 1, 8}},
        {2560, 248320, {64, 16, 4, 4}},
        {4096, 10240, {64, 16, 2, 4}},
        {4096, 12288, {64, 16, 2, 4}},
        {4096, 24576, {64, 16, 2, 4}},
        {12288, 4096, {32, 32, 1, 4}},
        {4096, 4096, {32, 16, 2, 1}},
    };
    if (integrated) {
        for (const auto& e : igpu) {
            if (e.k == K && e.n == N) {
                return e.t;
            }
        }
        return MtTile{128, 16, 2, 4};
    }
    for (const auto& e : table) {
        if (e.k == K && e.n == N) {
            return e.t;
        }
    }
    return MtTile{64, 32, 4, 4};
}

// Arc Pro B70 sweep of the 27B shapes, per M-tiled launch class (M <= 16, <= 32, < 64, >= 64).
MtTile int8_tile(size_t K, size_t N, LaunchClass cls) {
    using Bands = std::array<MtTile, kTiledClasses>;
    const size_t band = tiled_band(cls);
    struct Entry {
        size_t k, n;
        Bands t;
    };
    static const Entry table[] = {
        {5120, 34816, {{{8, 128, 1, 4}, {8, 64, 4, 1}, {8, 128, 8, 2}, {8, 128, 8, 2}}}},     // gate_up (merged)
        {17408, 5120, {{{8, 32, 2, 4}, {8, 32, 2, 4}, {8, 64, 8, 2}, {8, 128, 8, 2}}}},       // down
        {5120, 16384, {{{8, 32, 2, 4}, {8, 64, 2, 2}, {8, 128, 2, 4}, {8, 128, 16, 1}}}},     // in_proj_qkvz
        {6144, 5120, {{{8, 32, 2, 4}, {8, 32, 2, 4}, {8, 64, 8, 2}, {8, 128, 8, 2}}}},        // out_proj / o_proj
        {5120, 14336, {{{8, 32, 2, 4}, {8, 64, 2, 2}, {8, 128, 8, 2}, {8, 128, 4, 2}}}},      // qkv
        {5120, 248320, {{{8, 128, 2, 4}, {8, 128, 4, 4}, {8, 128, 8, 2}, {8, 128, 16, 1}}}},  // lm_head
    };
    for (const auto& e : table) {
        if (e.k == K && e.n == N) {
            return e.t.at(band);
        }
    }
    static const Bands fallback = {{{8, 32, 2, 4}, {8, 64, 2, 2}, {8, 128, 8, 2}, {8, 128, 8, 2}}};
    return fallback.at(band);
}

size_t ceil_div(size_t a, size_t b) {
    return (a + b - 1) / b;
}

struct FcShape {
    size_t M, N, K;
};

// N and K from the [N, K] weights, M from the output (0 while it is dynamic).
FcShape fc_shape(const RuntimeParams& params) {
    const auto& w = params.get_input_layout(1).get_partial_shape();
    const size_t N = static_cast<size_t>(w[0].get_length());
    const size_t K = static_cast<size_t>(w[1].get_length());
    const auto& out = params.output_layouts[0];
    return {out.is_dynamic() ? 0 : ov::shape_size(out.get_shape()) / N, N, K};
}

bool is_integrated(const RuntimeParams& params) {
    return params.get_device_info().dev_type == device_type::integrated_gpu;
}

struct Epilogue {
    TernoclPostop postop;
    size_t other_dep;  // dependency index of the eltwise operand
    bool out_f32;
};

Epilogue epilogue(const RuntimeParams& params) {
    const auto& desc = params.typed_desc<fully_connected>();
    size_t other_dep = 0;
    const auto postop = ternocl_int2_postop(params.fused_desc, desc->bias.is_valid(), &other_dep);
    OPENVINO_ASSERT(postop.has_value(), "[GPU] ternocl int2: ", desc->id, " has no folded epilogue for its fused chain");
    return {*postop, other_dep, params.output_layouts[0].data_type == data_types::f32};
}

void set_tiled_dispatch(WorkGroupSizes& wgs, const MtTile& t, const FcShape& s) {
    const size_t tn = static_cast<size_t>(t.mt_n * t.wg_n), tm = static_cast<size_t>(t.mt_m * t.wg_m);
    wgs.local = {16 * static_cast<size_t>(t.wg_n * t.wg_m), 1, 1};
    wgs.global = {ceil_div(s.N, tn) * wgs.local[0], ceil_div(s.M, tm), 1};
}

std::string tile_options(const MtTile& t) {
    return " -DMT_M=" + std::to_string(t.mt_m) + " -DMT_N=" + std::to_string(t.mt_n) + " -DWG_M=" + std::to_string(t.wg_m) +
           " -DWG_N=" + std::to_string(t.wg_n) + " -cl-intel-256-GRF-per-thread";
}

// ternocl_prequant_prefill_min_m (0 = off): from that many rows on, the pre-quantized int8 DPAS GEMM
// (ternocl_int2_dpas_prefill.hpp). Long-K FCs (down projection) at M >= 512 take a tall tile walked column-first:
// 2 row blocks x 8 sub-groups stacked = 128 x 16 (5120 x 17408, M 1024: 3.3-3.5 ms vs 4.3 TernOCL; at M 256 the
// wide tile is faster, 0.7 vs 1.1 ms). Others: 4 row blocks x 8 sub-groups side by side = 32 x 128, row-first.
bool prequant_tall(const FcShape& s) {
    return s.K >= 2 * s.N && s.M >= 512;
}
size_t prequant_rows(const FcShape& s) {
    return prequant_tall(s) ? 128 : 32;
}
size_t prequant_cols(const FcShape& s) {
    return prequant_tall(s) ? 16 : 128;
}
// M padded to whole row tiles: the quantized activations of the padding rows are zeros.
size_t prequant_padded_m(const FcShape& s) {
    return ceil_div(s.M, prequant_rows(s)) * prequant_rows(s);
}
// u2 takes whole column tiles. u1 always runs M > 2 here: its dp4a GEMV is SLM-bound past 2 rows
// (4096 x 4096: M 1/2/5/8 = 63/78/173/358 us vs DPAS ~100 us), and its kernels clamp a column tail.
bool prequant_takes(const FcShape& s, uint32_t min_m, bool u1) {
    if (u1) {
        return s.M > 2;
    }
    return min_m != 0 && s.M >= min_m && s.N % prequant_cols(s) == 0 && s.K % kTernoclGroupSize == 0;
}

// Binary u1 weights (enable_ternocl_u1) in OpenVINO's u1 layout, read in place: no weights reorder.
bool is_u1(const RuntimeParams& params) {
    return params.get_input_layout(1).data_type == data_types::u1;
}
constexpr size_t kU1GemvCols = 8;  // output columns per sub-group in the u1 GEMV

enum class TernoclKernel {
    upcvt,
    quant,
    int8_gemm,
    fwht,
    pq_weights_to_rows,
    pq_scales_to_rows,
    pq_quant,
    pq_gemm,
    pq_gemm_tall,
    u1_quant,  // per call, for the u1 GEMV (M <= 2)
    u1_gemv,
};

// One kernel per program: TERNOCL_SELECT_KERNELS drops the other kernels of the source.
// The tile depends only on (K, N, launch class, device), so a stage serves every M of its class.
class TernoclStageGenerator : public KernelGenerator {
public:
    TernoclStageGenerator(TernoclKernel kind, LaunchClass cls) : KernelGenerator("ternocl_int2", suffix(kind, cls)), m_kind(kind), m_cls(cls) {}

    [[nodiscard]] KernelData get_kernel_data(const RuntimeParams& params) const override {
        const std::string name = kernel_name();
        std::string selector = name;
        std::transform(selector.begin(), selector.end(), selector.begin(), [](unsigned char c) {
            return static_cast<char>(std::toupper(c));
        });

        KernelData kd;
        kd.code = std::make_shared<KernelString>();
        kd.code->language = KernelLanguage::OCLC_V2;
        kd.code->entry_point = get_entry_point(params);
        kd.code->options = get_build_options(params);
        kd.code->batch_compilation = false;
        kd.code->str =
            "#define TERNOCL_SELECT_KERNELS\n#define TERNOCL_KERNEL_" + selector + "\n#define " + name + " " + kd.code->entry_point + "\n" + source();

        kd.params.arguments = get_arguments_desc(params);
        kd.params.layerID = params.desc->id;
        kd.update_dispatch_data_func = get_dispatch_data_func();
        GPU_DEBUG_TRACE_DETAIL << "[ternocl-int2] " << params.desc->id << " " << name << ": " << kd.code->options << std::endl;
        return kd;
    }

    [[nodiscard]] DispatchDataFunc get_dispatch_data_func() const override {
        return DispatchDataFunc{[kind = m_kind, cls = m_cls](const RuntimeParams& params, KernelData& kd, ImplRuntimeParams*) {
            const auto s = fc_shape(params);
            auto& wgs = kd.params.workGroups;
            std::vector<int32_t> scalars;
            switch (kind) {
            case TernoclKernel::upcvt:
                if (is_gemv(cls)) {
                    const auto g = gemv_tile(s.K, s.N, is_integrated(params));
                    const size_t wgn = static_cast<size_t>(g.wgn);
                    wgs.local = {wgn * static_cast<size_t>(g.ls), 1, 1};
                    wgs.global = {ceil_div(s.N, wgn) * wgs.local[0], ceil_div(s.M, gemv_rows(cls)), 1};
                } else {
                    set_tiled_dispatch(wgs, mt_tile(s.K, s.N, cls, is_integrated(params)), s);
                }
                scalars = {static_cast<int32_t>(s.M), static_cast<int32_t>(s.N), static_cast<int32_t>(s.K)};
                break;
            case TernoclKernel::quant:
                // SA[g, m] = 127 / absmax of row m over group g: one sub-group per (row, group).
                wgs.local = {16, 1, 1};
                wgs.global = {(s.K / kTernoclGroupSize) * 16, s.M, 1};
                scalars = {static_cast<int32_t>(s.M), static_cast<int32_t>(s.K)};
                break;
            case TernoclKernel::int8_gemm:
                set_tiled_dispatch(wgs, int8_tile(s.K, s.N, cls), s);
                scalars = {static_cast<int32_t>(s.M), static_cast<int32_t>(s.N), static_cast<int32_t>(s.K)};
                break;
            case TernoclKernel::fwht: {
                // One work-group of B/8 items per B-wide block.
                const size_t block = params.typed_desc<fully_connected>()->hadamard_block;
                wgs.local = {block / 8, 1, 1};
                wgs.global = {s.M * (s.K / block) * (block / 8), 1, 1};
                scalars = {static_cast<int32_t>(s.K), params.typed_desc<fully_connected>()->hadamard_signs.empty() ? 0 : 1};
                break;
            }
            case TernoclKernel::pq_weights_to_rows:
            case TernoclKernel::pq_scales_to_rows:
                wgs.global = {s.N, kind == TernoclKernel::pq_weights_to_rows ? s.K / kTernoclPackFactor : s.K / kTernoclGroupSize, 1};
                wgs.local = {s.N % 16 == 0 ? size_t{16} : size_t{1}, 1, 1};
                break;
            case TernoclKernel::pq_quant:
                // One sub-group per (row < Mp, group).
                wgs.global = {prequant_padded_m(s) * (s.K / kTernoclGroupSize) * 16, 1, 1};
                wgs.local = {128, 1, 1};
                scalars = {static_cast<int32_t>(s.M), static_cast<int32_t>(prequant_padded_m(s))};
                break;
            case TernoclKernel::pq_gemm:
            case TernoclKernel::pq_gemm_tall:
                wgs.global = {(prequant_padded_m(s) / prequant_rows(s)) * ceil_div(s.N, prequant_cols(s)) * 128, 1, 1};
                wgs.local = {128, 1, 1};
                scalars = {static_cast<int32_t>(s.M), static_cast<int32_t>(prequant_padded_m(s))};
                break;
            case TernoclKernel::u1_quant:
                // One sub-group per (row, group).
                wgs.global = {s.M * (s.K / kTernoclGroupSize) * 16, 1, 1};
                wgs.local = {16, 1, 1};
                break;
            case TernoclKernel::u1_gemv:
                // 8 sub-groups of kU1GemvCols output columns per work-group.
                wgs.global = {ceil_div(s.N, 8 * kU1GemvCols) * 128, 1, 1};
                wgs.local = {128, 1, 1};
                break;
            }
            kd.params.scalars.clear();
            for (const auto v : scalars) {
                ScalarDescriptor d;
                d.t = ScalarDescriptor::Types::INT32;
                d.v.s32 = v;
                kd.params.scalars.push_back(d);
            }
        }};
    }

protected:
    // Inputs: {A, B, S, Other, Bias, Hadamard signs, B rows, S rows}.
    // Scratch: {[rotated A], [SA] or [XD, XS, XZ]}, or (u1 GEMV) {XQ, XS, XZ}.
    [[nodiscard]] Arguments get_arguments_desc(const RuntimeParams& params) const override {
        using T = ArgumentDescriptor::Types;
        const bool rotated = params.typed_desc<fully_connected>()->hadamard_block != 0;
        const ArgumentDescriptor a = rotated ? ArgumentDescriptor{T::INTERNAL_BUFFER, 0} : ArgumentDescriptor{T::INPUT, 0};
        const ArgumentDescriptor sa{T::INTERNAL_BUFFER, rotated ? 1U : 0U};
        switch (m_kind) {
        case TernoclKernel::upcvt:  // A, B, S, C, Other, Bias, M, N, K
            return {a, {T::INPUT, 1}, {T::INPUT, 2}, {T::OUTPUT, 0}, {T::INPUT, 3}, {T::INPUT, 4}, {T::SCALAR, 0}, {T::SCALAR, 1}, {T::SCALAR, 2}};
        case TernoclKernel::quant:  // A, SA, Aq (not written in QMODE 1), M, K
            return {a, sa, a, {T::SCALAR, 0}, {T::SCALAR, 1}};
        case TernoclKernel::int8_gemm:  // A, Aq (unused), SA, B, SB, C, Other, Bias, M, N, K
            return {a, a, sa, {T::INPUT, 1}, {T::INPUT, 2}, {T::OUTPUT, 0}, {T::INPUT, 3}, {T::INPUT, 4}, {T::SCALAR, 0}, {T::SCALAR, 1}, {T::SCALAR, 2}};
        case TernoclKernel::fwht:  // x, signs, H_B(s * x) / sqrt(B), K, has_signs
            return {{T::INPUT, 0}, {T::INPUT, 5}, {T::INTERNAL_BUFFER, 0}, {T::SCALAR, 0}, {T::SCALAR, 1}};
        case TernoclKernel::pq_weights_to_rows:  // packed B, B rows
            return {{T::INPUT, 1}, {T::INPUT, 6}};
        case TernoclKernel::pq_scales_to_rows:  // S, S rows
            return {{T::INPUT, 2}, {T::INPUT, 7}};
        case TernoclKernel::pq_quant: {  // A, XS, XZ, XD, M, Mp
            const uint32_t base = rotated ? 1U : 0U;
            return {a, {T::INTERNAL_BUFFER, base + 1}, {T::INTERNAL_BUFFER, base + 2}, {T::INTERNAL_BUFFER, base}, {T::SCALAR, 0}, {T::SCALAR, 1}};
        }
        case TernoclKernel::pq_gemm:
        case TernoclKernel::pq_gemm_tall: {  // XD, XS, XZ, B rows (u1: B in place), S rows, C, Other, Bias, M, Mp
            const uint32_t base = rotated ? 1U : 0U;
            return {{T::INTERNAL_BUFFER, base},
                    {T::INTERNAL_BUFFER, base + 1},
                    {T::INTERNAL_BUFFER, base + 2},
                    {T::INPUT, is_u1(params) ? 1U : 6U},
                    {T::INPUT, 7},
                    {T::OUTPUT, 0},
                    {T::INPUT, 3},
                    {T::INPUT, 4},
                    {T::SCALAR, 0},
                    {T::SCALAR, 1}};
        }
        case TernoclKernel::u1_quant:  // A, XQ, XS, XZ
            return {{T::INPUT, 0}, {T::INTERNAL_BUFFER, 0}, {T::INTERNAL_BUFFER, 1}, {T::INTERNAL_BUFFER, 2}};
        case TernoclKernel::u1_gemv:  // XQ, XS, XZ, B, S, C, Other, Bias
            return {{T::INTERNAL_BUFFER, 0},
                    {T::INTERNAL_BUFFER, 1},
                    {T::INTERNAL_BUFFER, 2},
                    {T::INPUT, 1},
                    {T::INPUT, 2},
                    {T::OUTPUT, 0},
                    {T::INPUT, 3},
                    {T::INPUT, 4}};
        }
        OPENVINO_THROW("[GPU] ternocl int2: unknown kernel");
    }

    // The base options (OpenCL C version, large allocations) plus the kernel's tile and epilogue.
    [[nodiscard]] std::string get_build_options(const RuntimeParams& params) const override {
        const auto s = fc_shape(params);
        const auto ep = epilogue(params);
        const std::string epi = " -DPOSTOP=" + std::to_string(static_cast<int>(ep.postop)) + (ep.out_f32 ? " -DOUT_F32" : "");
        // The TernOCL kernels are scheduled by hand; -cl-mad-enable makes IGC slow the int8 DPAS GEMM by 16-20% (prefill,
        // Arc Pro B70 and Arc 140V) and does not change the GEMV. Keep the other base options.
        static constexpr std::string_view mad_enable = " -cl-mad-enable";
        std::string opts = KernelGenerator::get_build_options(params);
        if (const auto pos = opts.find(mad_enable); pos != std::string::npos) {
            opts.erase(pos, mad_enable.size());
        }
        switch (m_kind) {
        case TernoclKernel::upcvt:
            if (is_gemv(m_cls)) {
                const auto g = gemv_tile(s.K, s.N, is_integrated(params));
                opts += " -DSGM=" + std::to_string(gemv_rows(m_cls)) + " -DNSG_N=" + std::to_string(g.wgn / 16) + " -DLS=" + std::to_string(g.ls) +
                        " -DU=" + std::to_string(g.u) + " -DPF=0";
            } else {
                opts += tile_options(mt_tile(s.K, s.N, m_cls, is_integrated(params)));
            }
            return opts + epi;
        case TernoclKernel::quant:
            return opts + " -cl-fp32-correctly-rounded-divide-sqrt -DQMODE=1";
        case TernoclKernel::int8_gemm:
            return opts + " -cl-fp32-correctly-rounded-divide-sqrt -DQMODE=1" + tile_options(int8_tile(s.K, s.N, m_cls)) + epi;
        case TernoclKernel::fwht:
            return opts + " -DHB=" + std::to_string(params.typed_desc<fully_connected>()->hadamard_block);
        case TernoclKernel::pq_weights_to_rows:
        case TernoclKernel::pq_scales_to_rows:
        case TernoclKernel::pq_quant:
        case TernoclKernel::pq_gemm:
        case TernoclKernel::pq_gemm_tall:
            opts += " -cl-intel-256-GRF-per-thread -DN=" + std::to_string(s.N) + " -DK=" + std::to_string(s.K) + epi + (is_u1(params) ? " -DU1=1" : "");
            return opts + (m_kind == TernoclKernel::pq_gemm_tall ? " -DRB=2 -DSGR=8 -DROWFAST=0" : " -DRB=4 -DSGR=1 -DROWFAST=1");
        case TernoclKernel::u1_quant:
        case TernoclKernel::u1_gemv:
            return opts + " -DU1=1 -DN=" + std::to_string(s.N) + " -DK=" + std::to_string(s.K) + " -DMR=" + std::to_string(gemv_rows(m_cls)) +
                   " -DGROWS=" + std::to_string(kU1GemvCols) + epi;
        }
        OPENVINO_THROW("[GPU] ternocl int2: unknown kernel");
    }

private:
    static std::string suffix(TernoclKernel kind, LaunchClass cls) {
        switch (kind) {
        case TernoclKernel::upcvt:
            return "upcvt" + std::to_string(class_index(cls));
        case TernoclKernel::quant:
            return "quant";
        case TernoclKernel::int8_gemm:
            return "int8_" + std::to_string(class_index(cls));
        case TernoclKernel::fwht:
            return "fwht";
        case TernoclKernel::pq_weights_to_rows:
            return "pq_wrows";
        case TernoclKernel::pq_scales_to_rows:
            return "pq_srows";
        case TernoclKernel::pq_quant:
            return "pq_quant";
        case TernoclKernel::pq_gemm:
            return "pq_gemm";
        case TernoclKernel::pq_gemm_tall:
            return "pq_gemm_tall";
        case TernoclKernel::u1_quant:
            return "u1_quant" + std::to_string(class_index(cls));
        case TernoclKernel::u1_gemv:
            return "u1_gemv" + std::to_string(class_index(cls));
        }
        return {};
    }

    [[nodiscard]] std::string kernel_name() const {
        switch (m_kind) {
        case TernoclKernel::upcvt:
            return is_gemv(m_cls) ? "int2_fp16_upcvt_gemm" : "int2_fp16_upcvt_gemm_mt";
        case TernoclKernel::quant:
            return "quant_a";
        case TernoclKernel::int8_gemm:
            return "int2_int8_gemm_mt";
        case TernoclKernel::fwht:
            return "hadamard_fwht";
        case TernoclKernel::pq_weights_to_rows:
            return "weights_to_rows";
        case TernoclKernel::pq_scales_to_rows:
            return "scales_to_rows";
        case TernoclKernel::pq_quant:
            return "quant_a";
        case TernoclKernel::pq_gemm:
        case TernoclKernel::pq_gemm_tall:
            return "gemm";
        case TernoclKernel::u1_quant:
            return "quant_gemv_u1";
        case TernoclKernel::u1_gemv:
            return "gemv_u1";
        }
        return {};
    }

    [[nodiscard]] const char* source() const {
        switch (m_kind) {
        case TernoclKernel::upcvt:
            return kTernoclUpcvtSource;
        case TernoclKernel::quant:
        case TernoclKernel::int8_gemm:
            return kTernoclInt8Source;
        case TernoclKernel::fwht:
            return kTernoclFwhtSource;
        case TernoclKernel::pq_weights_to_rows:
        case TernoclKernel::pq_scales_to_rows:
        case TernoclKernel::pq_quant:
        case TernoclKernel::pq_gemm:
        case TernoclKernel::pq_gemm_tall:
        case TernoclKernel::u1_quant:
        case TernoclKernel::u1_gemv:
            return kTernoclDpasPrefillSource;
        }
        return "";
    }

    TernoclKernel m_kind;
    LaunchClass m_cls;
};

}  // namespace

// Stages: the up-convert GEMM per launch class, the int8 prefill (quant_a + GEMM per M-tiled class),
// the opt-in pre-quantized int8 DPAS prefill (one-time weight / scale relayouts, quant_a, GEMM per tile shape)
// the FWHT of rotated-basis checkpoints, and for binary u1 weights a GEMV (M <= 2) and the pre-quantized
// GEMM. A dynamic-shape impl builds all classes and picks one per execution. A static-shape impl builds
// only its own class.
class fully_connected_ternocl_int2 : public PrimitiveImplOCL {
public:
    DECLARE_OBJECT_TYPE_SERIALIZATION(cldnn::ocl::fully_connected_ternocl_int2)

    // upcvt per launch class, int8_gemm per M-tiled class; quant and fwht do not depend on the class.
    std::array<Stage::Ptr, kLaunchClasses> upcvt = make_stages<kLaunchClasses>(TernoclKernel::upcvt, 0);
    Stage::Ptr quant = make_stage<TernoclStageGenerator>(TernoclKernel::quant, LaunchClass::gemv_m1);
    std::array<Stage::Ptr, kTiledClasses> int8_gemm = make_stages<kTiledClasses>(TernoclKernel::int8_gemm, kGemvClasses);
    Stage::Ptr fwht = make_stage<TernoclStageGenerator>(TernoclKernel::fwht, LaunchClass::gemv_m1);
    // Pre-quantized int8 DPAS prefill: the relayouts run once per weights buffer, not per execution.
    Stage::Ptr pq_weights_to_rows = make_stage<TernoclStageGenerator>(TernoclKernel::pq_weights_to_rows, LaunchClass::gemv_m1);
    Stage::Ptr pq_scales_to_rows = make_stage<TernoclStageGenerator>(TernoclKernel::pq_scales_to_rows, LaunchClass::gemv_m1);
    Stage::Ptr pq_quant = make_stage<TernoclStageGenerator>(TernoclKernel::pq_quant, LaunchClass::gemv_m1);
    Stage::Ptr pq_gemm = make_stage<TernoclStageGenerator>(TernoclKernel::pq_gemm, LaunchClass::gemv_m1);
    Stage::Ptr pq_gemm_tall = make_stage<TernoclStageGenerator>(TernoclKernel::pq_gemm_tall, LaunchClass::gemv_m1);
    // u1 GEMV for M = 1 and 2: activation quantization and dp4a GEMV.
    std::array<Stage::Ptr, 2> u1_quant = make_stages<2>(TernoclKernel::u1_quant, 0);
    std::array<Stage::Ptr, 2> u1_gemv = make_stages<2>(TernoclKernel::u1_gemv, 0);

    fully_connected_ternocl_int2() : PrimitiveImplOCL("ternocl_int2") {}
    fully_connected_ternocl_int2(const program_node& node, const RuntimeParams& params) : fully_connected_ternocl_int2() {
        const auto& desc = params.typed_desc<fully_connected>();
        _pq_min_m = node.get_program().get_config().get_ternocl_prequant_prefill_min_m();
        auto add = [&](Stage::Ptr& stage) {
            add_stage(stage, params);
            OPENVINO_ASSERT(has_stage(stage), "[GPU] ternocl int2: failed to generate a kernel for ", node.id());
        };
        if (is_u1(params)) {
            // u1 weights stay in OpenVINO's layout; only the scales get a row-major copy.
            _u1 = true;
            const auto s = fc_shape(params);
            if (params.is_dynamic()) {
                for (size_t i = 0; i < u1_gemv.size(); ++i) {
                    add(u1_quant[i]);
                    add(u1_gemv[i]);
                }
                add(pq_scales_to_rows);
                add(pq_quant);
                add(pq_gemm);
                if (s.K >= 2 * s.N) {
                    add(pq_gemm_tall);
                }
            } else if (s.M <= 2) {
                add(u1_quant[s.M - 1]);
                add(u1_gemv[s.M - 1]);
            } else {
                add(pq_scales_to_rows);
                add(pq_quant);
                add(prequant_tall(s) ? pq_gemm_tall : pq_gemm);
            }
            return;
        }
        // The weights input is the u2 constant at build time and the packed one once this reorder is folded.
        const auto& wei_layout = params.get_input_layout(1);
        auto packed_layout = wei_layout;
        packed_layout.format = format::is_os_yx_isv16_ternary;
        _weights_reorder_params = std::make_shared<WeightsReorderParams>(wei_layout, packed_layout);
        const bool int8 = node.get_program().get_config().get_ternocl_int2_int8_prefill();
        if (desc->hadamard_block != 0) {
            add(fwht);
        }
        if (params.is_dynamic()) {
            for (size_t i = 0; i < (int8 ? kGemvClasses : kLaunchClasses); ++i) {
                add(upcvt[i]);
            }
            if (int8) {
                add(quant);
                for (auto& stage : int8_gemm) {
                    add(stage);
                }
            }
            // The wide tile needs whole 128-column tiles, the tall one (long K, M >= 512) 16-column ones.
            const auto s = fc_shape(params);
            const bool wide = s.N % 128 == 0, tall = s.K >= 2 * s.N;
            if (_pq_min_m != 0 && s.K % kTernoclGroupSize == 0 && (wide || tall)) {
                add(pq_weights_to_rows);
                add(pq_scales_to_rows);
                add(pq_quant);
                if (wide) {
                    add(pq_gemm);
                }
                if (tall) {
                    add(pq_gemm_tall);
                }
            }
        } else {
            const auto s = fc_shape(params);
            const auto cls = launch_class(s.M);
            if (prequant_takes(s, _pq_min_m, false)) {
                add(pq_weights_to_rows);
                add(pq_scales_to_rows);
                add(pq_quant);
                add(prequant_tall(s) ? pq_gemm_tall : pq_gemm);
            } else if (int8 && !is_gemv(cls)) {
                add(quant);
                add(int8_gemm[tiled_band(cls)]);
            } else {
                add(upcvt[class_index(cls)]);
            }
        }
    }

    [[nodiscard]] std::unique_ptr<primitive_impl> clone() const override {
        auto copy = make_deep_copy<fully_connected_ternocl_int2>(this);
        copy->_had_signs = _had_signs;
        copy->_pq_min_m = _pq_min_m;
        copy->_u1 = _u1;
        copy->_pq = _pq;
        return copy;
    }

    void save(cldnn::BinaryOutputBuffer& ob) const override {
        PrimitiveImplOCL::save(ob);
        ob << _pq_min_m;
        ob << _u1;
    }

    void load(cldnn::BinaryInputBuffer& ib) override {
        PrimitiveImplOCL::load(ib);
        ib >> _pq_min_m;
        ib >> _u1;
    }

    // Scratch comes from the network memory pool, so it is shared across primitives
    // and resized with M: [had] f16 [M, K] rotated activation, [int8] f16 [K/128, LDSA(M)] scales,
    // [pre-quantized] int8 [Mp, K] activations in the DPAS A layout, f32 [K/128, Mp] scales and scale * sum,
    // [u1 GEMV] int8 [M, K] activations in dp4a order, f32 [M, K/128] scales and 0.5 * sum * scale.
    std::vector<BufferDescriptor> get_internal_buffer_descs(const RuntimeParams& params) const override {
        if (params.output_layouts[0].is_dynamic()) {
            return {};
        }
        const auto s = fc_shape(params);
        std::vector<BufferDescriptor> descs;
        if (has_stage(fwht)) {
            descs.emplace_back(s.M * s.K, ov::element::f16);
        }
        if (runs_u1_gemv(s)) {
            descs.emplace_back(s.M * s.K, ov::element::u8);
            descs.emplace_back(s.M * (s.K / kTernoclGroupSize), ov::element::f32);
            descs.emplace_back(s.M * (s.K / kTernoclGroupSize), ov::element::f32);
        } else if (runs_prequant(s)) {
            const size_t Mp = prequant_padded_m(s);
            descs.emplace_back(Mp * s.K, ov::element::i8);
            descs.emplace_back((s.K / kTernoclGroupSize) * Mp, ov::element::f32);
            descs.emplace_back((s.K / kTernoclGroupSize) * Mp, ov::element::f32);
        } else if (runs_int8(s.M)) {
            descs.emplace_back((s.K / kTernoclGroupSize) * ((s.M + 31) & ~size_t{31}), ov::element::f16);
        }
        return descs;
    }

    [[nodiscard]] std::vector<size_t> get_stages_execution_order(const kernel_impl_params& params) const override {
        if (!is_dynamic()) {
            // The relayouts are not part of an execution (see bind_prequant_rows).
            std::vector<size_t> order;
            std::copy_if(_order.begin(), _order.end(), std::back_inserter(order), [this](size_t i) {
                return i != stage_index(pq_weights_to_rows) && i != stage_index(pq_scales_to_rows);
            });
            return order;
        }
        const auto s = fc_shape(params);
        const size_t M = s.M;
        const auto cls = launch_class(M);
        std::vector<size_t> order;
        if (has_stage(fwht)) {
            order.push_back(stage_index(fwht));
        }
        if (runs_u1_gemv(s)) {
            order.push_back(stage_index(u1_quant[M - 1]));
            order.push_back(stage_index(u1_gemv[M - 1]));
        } else if (runs_prequant(s)) {
            order.push_back(stage_index(pq_quant));
            order.push_back(stage_index(prequant_tall(s) ? pq_gemm_tall : pq_gemm));
        } else if (runs_int8(M)) {
            order.push_back(stage_index(quant));
            order.push_back(stage_index(int8_gemm[tiled_band(cls)]));
        } else {
            order.push_back(stage_index(upcvt[class_index(cls)]));
        }
        return order;
    }

    // Runs the stages back to back and returns the last stage's event.
    event::ptr execute(const std::vector<event::ptr>& events, primitive_inst& instance) override {
        kernel_dump_info.clear_entries();
        if (instance.can_be_optimized()) {
            return instance.get_network().get_stream().aggregate_events(events, events.size() > 1, instance.is_output());
        }
        update_rt_params(instance);
        std::vector<event::ptr> deps = events;
        if (has_stage(fwht) && !_had_signs) {
            // Not uploaded at impl creation: impls are created in parallel, and the service stream
            // is not thread-safe on Level Zero.
            const auto& signs = instance.get_impl_params()->typed_desc<fully_connected>()->hadamard_signs;
            if (!signs.empty()) {
                OPENVINO_ASSERT(signs.size() == fc_shape(*instance.get_impl_params()).K, "[GPU] ternocl int2: hadamard signs length mismatch");
                _had_signs = instance.get_network().get_engine().allocate_memory(
                    layout{ov::PartialShape{static_cast<int64_t>(signs.size())}, data_types::i8, format::bfyx},
                    allocation_type::usm_device,
                    false);
                deps.push_back(_had_signs->copy_from(instance.get_network().get_stream(), signs.data(), false));
                for (auto& stage : _stages) {
                    stage->kd.need_args_update = true;
                }
            }
        }
        if (runs_prequant(fc_shape(*instance.get_impl_params()))) {
            bind_prequant_rows(instance, deps);
        }
        event::ptr ev;
        for (const auto i : get_stages_execution_order(*instance.get_impl_params())) {
            ev = execute_stage(deps, instance, *_stages[i]);
            deps = {ev};
        }
        return ev;
    }

    [[nodiscard]] kernel_arguments_data get_arguments(const primitive_inst& instance) const override {
        const auto& fc = static_cast<const fully_connected_inst&>(instance);
        const auto& params = *instance.get_impl_params();
        const auto ep = epilogue(params);
        const auto in = instance.input_memory_ptr(0);
        // Dependencies are input, weights, [bias], scale, [zero point].
        const size_t scale_dep = params.typed_desc<fully_connected>()->bias.is_valid() ? 3 : 2;

        kernel_arguments_data args;
        // Unused Other / Bias / signs / row-copy slots are never read, but need a valid buffer.
        args.inputs = {in,
                       fc.weights_memory(),
                       instance.dep_memory_ptr(scale_dep),
                       ternocl_postop_reads_other(ep.postop) ? instance.dep_memory_ptr(ep.other_dep) : in,
                       ep.postop == TernoclPostop::bias ? fc.bias_memory() : in,
                       _had_signs ? _had_signs : in,
                       _pq_rows.weights ? _pq_rows.weights : in,
                       _pq_rows.scales ? _pq_rows.scales : in};
        args.outputs = {instance.output_memory_ptr(0)};
        const auto& scratch = instance.get_intermediates_memories();
        args.intermediates = {scratch.begin(), scratch.end()};
        return args;
    }

private:
    // hadamard_signs as i8 [K], uploaded at the first execution.
    memory::ptr _had_signs;

    // ternocl_prequant_prefill_min_m of the program (0 = off).
    uint32_t _pq_min_m = 0;
    // Binary u1 weights: the u1 GEMV for M <= 2, the pre-quantized GEMM (on the weights in place) above.
    bool _u1 = false;
    // Row-major copies for the pre-quantized prefill: weights as codes [N, K/16] words (not for u1), scales f16 [N, K/128].
    struct PrequantRows {
        memory::ptr weights, scales;
    };
    // Shared by the clones of an impl. The copies are keyed by the weights buffer, so nodes that share an impl
    // through the impl cache keep their own; they live as long as the impl and its clones.
    struct PrequantState {
        std::mutex m;
        std::map<const void*, PrequantRows> rows;
    };
    std::shared_ptr<PrequantState> _pq = std::make_shared<PrequantState>();
    // The copies the stage arguments are bound to.
    PrequantRows _pq_rows;

    // Binds the row-major copies of this node's weights, building them on the network stream at their first use.
    void bind_prequant_rows(primitive_inst& instance, std::vector<event::ptr>& deps) {
        const auto& fc = static_cast<const fully_connected_inst&>(instance);
        const auto wmem = fc.weights_memory();
        const auto s = fc_shape(*instance.get_impl_params());
        // The device buffer, so the memory objects of one shared constant map to one copy.
        const void* key = wmem->buffer_ptr() != nullptr ? wmem->buffer_ptr() : static_cast<const void*>(wmem.get());
        std::lock_guard<std::mutex> lock(_pq->m);
        auto it = _pq->rows.find(key);
        const bool build = it == _pq->rows.end();
        if (build) {
            auto& engine = instance.get_network().get_engine();
            PrequantRows rows;
            if (!_u1) {
                rows.weights = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(s.N * s.K / 4)}, data_types::u8, format::bfyx},
                                                      allocation_type::usm_device,
                                                      false);
            }
            rows.scales = engine.allocate_memory(layout{ov::PartialShape{static_cast<int64_t>(s.N * (s.K / kTernoclGroupSize))}, data_types::f16, format::bfyx},
                                                 allocation_type::usm_device,
                                                 false);
            it = _pq->rows.emplace(key, rows).first;
        }
        if (build || _pq_rows.weights != it->second.weights || _pq_rows.scales != it->second.scales) {
            _pq_rows = it->second;
            for (auto& stage : _stages) {
                stage->kd.need_args_update = true;
            }
        }
        if (build) {
            for (auto* stage : {pq_weights_to_rows.get(), pq_scales_to_rows.get()}) {
                if (_u1 && stage == pq_weights_to_rows.get()) {
                    continue;
                }
                stage->kd.need_dispatch_data_update = true;
                deps = {execute_stage(deps, instance, *stage)};
            }
        }
    }

    template <size_t Count>
    std::array<Stage::Ptr, Count> make_stages(TernoclKernel kind, size_t first_class) {
        std::array<Stage::Ptr, Count> stages;
        for (size_t i = 0; i < Count; ++i) {
            stages[i] = make_stage<TernoclStageGenerator>(kind, class_at(first_class + i));
        }
        return stages;
    }

    [[nodiscard]] size_t stage_index(const Stage::Ptr& stage) const {
        return static_cast<size_t>(std::find(_stages.begin(), _stages.end(), stage.get()) - _stages.begin());
    }

    // The int8 prefill runs when its stages are built and M is in an M-tiled class.
    [[nodiscard]] bool runs_int8(size_t M) const {
        return has_stage(quant) && (!is_dynamic() || !is_gemv(launch_class(M)));
    }

    // The pre-quantized prefill runs when its stages are built, M reaches ternocl_prequant_prefill_min_m and
    // the GEMM of M's tile shape is built.
    [[nodiscard]] bool runs_prequant(const FcShape& s) const {
        if (!has_stage(pq_quant)) {
            return false;
        }
        return !is_dynamic() || (prequant_takes(s, _pq_min_m, _u1) && has_stage(prequant_tall(s) ? pq_gemm_tall : pq_gemm));
    }

    [[nodiscard]] bool runs_u1_gemv(const FcShape& s) const {
        return _u1 && s.M <= 2;
    }
};

// A forced impl type (unit tests) skips validate() and takes the first OCL manager,
// so FCs this impl rejects are handed to the next OCL FC manager.
static const ImplementationManager& stock_ocl_manager(const ImplementationManager& self, shape_types shape_type) {
    for (const auto& m : ov::intel_gpu::Registry<fully_connected>::get_implementations()) {
        if (m->get_impl_type() == impl_types::ocl && m->get_type_info() != self.get_type_info() && (m->get_shape_type() & shape_type) == shape_type) {
            return *m;
        }
    }
    OPENVINO_THROW("[GPU] ternocl int2: no OCL FullyConnected implementation to fall back to");
}

std::unique_ptr<primitive_impl> TernoclInt2FCImplementationManager::create_impl(const program_node& node, const kernel_impl_params& params) const {
    assert(node.is_type<fully_connected>());
    if (!validate_impl(node)) {
        return stock_ocl_manager(*this, get_shape_type(node)).create_impl(node, params);
    }

    const auto& desc = params.typed_desc<fully_connected>();
    GPU_DEBUG_TRACE << "[ternocl-int2] create " << node.id() << " N=" << fc_shape(params).N << " K=" << fc_shape(params).K
                    << " postop=" << static_cast<int>(epilogue(params).postop) << " out_f32=" << epilogue(params).out_f32
                    << " hadamard=" << desc->hadamard_block << " int8_prefill=" << node.get_program().get_config().get_ternocl_int2_int8_prefill()
                    << " prequant_prefill_min_m=" << node.get_program().get_config().get_ternocl_prequant_prefill_min_m()
                    << " u1=" << (params.get_input_layout(1).data_type == data_types::u1) << (params.is_dynamic() ? " dynamic" : " static") << std::endl;

    return std::make_unique<fully_connected_ternocl_int2>(node, params);
}

std::unique_ptr<primitive_impl> TernoclInt2FCImplementationManager::create_impl(const kernel_impl_params& params) const {
    if (params.input_layouts.size() < 2 || (params.input_layouts[1].data_type != data_types::u2 && params.input_layouts[1].data_type != data_types::u1)) {
        return stock_ocl_manager(*this, get_shape_type(params)).create_impl(params);
    }
    OPENVINO_NOT_IMPLEMENTED;
}

in_out_fmts_t TernoclInt2FCImplementationManager::query_formats(const program_node& node) const {
    if (!validate_impl(node)) {
        return stock_ocl_manager(*this, get_shape_type(node)).query_formats(node);
    }
    return ImplementationManager::query_formats(node);
}

}  // namespace ocl
}  // namespace cldnn

BIND_BINARY_BUFFER_WITH_TYPE(cldnn::ocl::fully_connected_ternocl_int2)
