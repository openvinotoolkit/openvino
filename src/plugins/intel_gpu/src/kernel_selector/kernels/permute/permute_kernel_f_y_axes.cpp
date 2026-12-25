// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "permute_kernel_f_y_axes.h"

#include <algorithm>
#include <cmath>
#include <string>

#include "common_tools.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {

constexpr size_t cSimpleMemCopyOpDivider = 4UL;
constexpr size_t c3DTransposeBufHeight = 4UL;
// The shape-agnostic kernel does not know F and Y at compile time. With x == 1 it uses this tile and handles F and Y
// that are not multiples of it; with x > 1 (memory copy along X) only X, which must be static, sets the block size.
constexpr size_t cShapeAgnosticTileSize = 16UL;

size_t GetDivisor(const size_t input_size) {
    for (size_t d : {16, 8, 4, 2}) {
        if (input_size % d == 0) {
            return d;
        }
    }

    return 1; // Fallback: Any integer divides evenly by 1
}

bool IsSimpleMemCopyOperation(const permute_params& params) {
    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    return !in.X().is_dynamic && !out.X().is_dynamic && in.X().v > 1 && in.GetLayout() == DataLayout::bfyx && out.GetLayout() == DataLayout::bfyx;
}

size_t GetSimpleMemCopyVecSize(const permute_params& params) {
    const size_t x = params.inputs[0].X().v;
    if (x >= 128 && x % 8 == 0) {
        return 8;
    }
    if (x % 4 == 0) {
        return 4;
    }
    return 2;
}

bool CanUseVectorFusedOpsInSimpleMemCopy(const permute_params& params, size_t vec_size) {
    if (params.has_dynamic_tensors()) {
        return false;
    }
    for (const auto& fop : params.fused_ops) {
        for (const auto& t : fop.tensors) {
            if (t.is_dynamic() || t.has_dynamic_pad() || t.PitchesDifferFromLogicalDims() || t.GetFirstElementOffset() != 0 || t.GetViewOffset() != 0) {
                return false;
            }
            if (t.X().v != 1 && (t.X().pitch != 1 || t.X().v % vec_size != 0)) {
                return false;
            }
        }
    }
    return true;
}

bool Is3DTranspose(const permute_params& params) {
    return !params.inputs[0].X().is_dynamic && params.inputs[0].X().v > 1 && params.inputs[0].GetLayout() != DataLayout::bfyx;
}

size_t GetFeatureBlockSize(const permute_params& params) {
    return std::min(GetDivisor(params.inputs[0].Feature().v), GetDivisor(params.inputs[0].Y().v));
}

size_t GetTileHeight(const permute_params& params) {
    if (params.is_shape_agnostic) {
        return params.inputs[0].X().v == 1 ? cShapeAgnosticTileSize : GetDivisor(params.inputs[0].X().v);
    }
    size_t min_divisor{};
    if (params.inputs[0].X().v == 1) {
        min_divisor = std::min(GetDivisor(params.inputs[0].Feature().v), GetDivisor(params.inputs[0].Y().v));
    } else {
        min_divisor = std::min({GetDivisor(params.inputs[0].Feature().v),
                                GetDivisor(params.inputs[0].Y().v),
                                GetDivisor(params.inputs[0].X().v)});
    }
    if (Is3DTranspose(params)) {
        return std::min(min_divisor, c3DTransposeBufHeight);
    }
    return min_divisor;
}

size_t GetTileWidth(const permute_params& params) {
    const Datatype input_type = params.inputs[0].GetDType();
    const Datatype output_type = params.outputs[0].GetDType();

    size_t min_divisor = GetTileHeight(params);
    if (IsSimpleMemCopyOperation(params)) {
        min_divisor = std::min(min_divisor, cSimpleMemCopyOpDivider);
    }

    // i64 uses a smaller tile to reduce register/SLM pressure, but only if
    // the resulting subgroup size is supported by the platform (Xe2+ lacks SIMD8).
    if ((input_type == Datatype::INT64) || (output_type == Datatype::INT64)) {
        size_t halved = min_divisor >= 4 ? min_divisor / 2 : min_divisor;
        const auto& supported = params.engineInfo.supportedSimdSizes;
        if (std::any_of(supported.begin(), supported.end(), [halved](size_t s) { return s == halved; }) || supported.empty()) {
            min_divisor = halved;
        }
    }
    if (input_type == Datatype::F16 || input_type == Datatype::BF16) {
        min_divisor = min_divisor * 2;
    }
    if (input_type == Datatype::INT8 || input_type == Datatype::UINT8) {
        min_divisor = min_divisor * 4;
    }

    if (params.inputs[0].X().v == 1) {
        return params.is_shape_agnostic ? min_divisor : std::min(params.inputs[0].Y().v, min_divisor);
    }
    return std::min(GetDivisor(params.inputs[0].X().v), min_divisor);
}

size_t GetTileSize(const permute_params& params) {
    return std::min(GetTileHeight(params), GetTileWidth(params));
}

// Condition, in terms of the output indices b, f, y and x of one vector, under which FUSED_OPS_VEC may load the fused
// inputs. It loads VEC_SIZE elements of every input along the vector axis through a vector pointer, so they have to be
// contiguous and the first one has to be aligned to the vector. Which input is padded or offset (for example the output
// of an in-place crop) is known only at run time, so the kernel checks the addresses of the first and the last element
// and loads element by element when they do not fit. An input with extent 1 along the vector axis is read as a scalar.
std::string GetFusedVecLoadCondition(const permute_params& params, Tensor::DataChannelName vec_axis) {
    const bool is_y = vec_axis == Tensor::DataChannelName::Y;
    std::string condition = "1";
    for (const auto& fused_op : params.fused_ops) {
        const FusedOpsCodeGenerator generator(fused_op);
        for (size_t input_id = 0; input_id < fused_op.tensors.size(); ++input_id) {
            const auto& tensor = fused_op.tensors[input_id];
            if ((is_y ? tensor.Y() : tensor.X()).v == 1) {
                continue;
            }
            std::vector<std::string> first_idx = {"(b)", "(f)", "(y)", "(x)"};
            std::vector<std::string> last_idx = first_idx;
            auto& vec_idx = last_idx[is_y ? 2 : 3];
            vec_idx = "((" + vec_idx + ") + VEC_SIZE - 1)";
            const auto first = generator.GetIdx(input_id, FusedOpsCodeGenerator::idx_desc(first_idx, tensor), true);
            const auto last = generator.GetIdx(input_id, FusedOpsCodeGenerator::idx_desc(last_idx, tensor), true);
            // The index macros expand to an unparenthesized sum, so the operands of % and - need parentheses.
            condition += " && ((" + first + ") % VEC_SIZE == 0) && ((" + last + ") - (" + first + ") == VEC_SIZE - 1)";
        }
    }
    return "(" + condition + ")";
}

}  // namespace

ParamsKey PermuteKernel_f_y_axes::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::INT64);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::INT64);
    k.EnableDifferentTypes();
    k.EnableInputLayout(DataLayout::b_fs_yx_fsv16);
    k.EnableOutputLayout(DataLayout::b_fs_yx_fsv16);
    k.EnableInputLayout(DataLayout::b_fs_yx_fsv32);
    k.EnableOutputLayout(DataLayout::b_fs_yx_fsv32);
    k.EnableInputLayout(DataLayout::b_fs_yx_fsv4);
    k.EnableOutputLayout(DataLayout::b_fs_yx_fsv4);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDynamicShapesSupport();
    return k;
}

JitConstants PermuteKernel_f_y_axes::GetJitConstants(const permute_params& params,
                                                     const CommonDispatchData& dispatchData) const {
    auto jit = Parent::GetJitConstants(params, dispatchData);

    const bool is_simple_mem_copy = IsSimpleMemCopyOperation(params);
    if (is_simple_mem_copy) {
        jit.AddConstant(MakeJitConstant("PERMUTE_SIMPLE_MEM_COPY", ""));
    } else if (Is3DTranspose(params)) {
        jit.AddConstant(MakeJitConstant("THREE_DIM_TRANSPOSE", ""));
    }

    const size_t vector_size = is_simple_mem_copy ? GetSimpleMemCopyVecSize(params) : std::min(GetTileSize(params), static_cast<size_t>(4));
    const size_t tile_width = is_simple_mem_copy ? vector_size : GetTileWidth(params);
    const size_t tile_size = is_simple_mem_copy ? static_cast<size_t>(1) : GetTileSize(params);
    const size_t j_times = is_simple_mem_copy ? static_cast<size_t>(1) : tile_size / vector_size;
    const size_t feature_block_size = is_simple_mem_copy ? static_cast<size_t>(1) : GetFeatureBlockSize(params);
    jit.AddConstant(MakeJitConstant("BLOCK_SIZE", tile_width));
    jit.AddConstant(MakeJitConstant("VEC_SIZE", vector_size));
    jit.AddConstant(MakeJitConstant("J_TIMES", j_times));
    jit.AddConstant(MakeJitConstant("TILE_SIZE", tile_size));
    jit.AddConstant(MakeJitConstant("FEATURE_BLOCK_SIZE", feature_block_size));

    const auto layout = params.inputs.front().GetLayout();
    if (!SimpleLayout(layout)) {
        const auto subgroup_size = Is3DTranspose(params) ? feature_block_size : tile_size;
        jit.AddConstant(MakeJitConstant("SUB_GROUP_SIZE", subgroup_size));
    }

    jit.Merge(MakeTypeJitConstants(params.inputs[0].GetDType(), "ACCUMULATOR"));

    if (!params.fused_ops.empty()) {
        const std::vector<std::string> original_output_order = {"b_idx", "f_out_idx", "y_out_idx", "x_idx"};
        const FusedOpsConfiguration conf_scalar = {"", original_output_order, "res", params.inputs[0].GetDType(), 1};
        if (is_simple_mem_copy && !CanUseVectorFusedOpsInSimpleMemCopy(params, vector_size)) {
            jit.AddConstant(MakeJitConstant("PERMUTE_FUSED_OPS_SCALAR", 1));
            jit.Merge(MakeFusedOpsJitConstants(params, {conf_scalar}));
        } else {
            const auto channel = (is_simple_mem_copy || Is3DTranspose(params)) ? Tensor::DataChannelName::X : Tensor::DataChannelName::Y;
            const FusedOpsConfiguration conf_vec = {"_VEC",
                                                    original_output_order,
                                                    "res",
                                                    params.inputs[0].GetDType(),
                                                    vector_size,
                                                    LoadType::LT_UNALIGNED,
                                                    BoundaryCheck::ENABLED,
                                                    IndexType::TENSOR_COORD,
                                                    channel};
            jit.Merge(MakeFusedOpsJitConstants(params, {conf_scalar, conf_vec}));
            if (params.is_shape_agnostic) {
                jit.AddConstant(MakeJitConstant("CAN_LOAD_FUSED_VEC(b, f, y, x)", GetFusedVecLoadCondition(params, channel)));
            }
        }
    }
    return jit;
}

static inline std::vector<size_t> GetGWS(const permute_params& params) {
    const auto& in = params.inputs[0];
    std::vector<size_t> gws;
    if (IsSimpleMemCopyOperation(params)) {
        const auto block_size = GetSimpleMemCopyVecSize(params);
        gws = {in.X().v / block_size, in.Y().v, in.Batch().v * in.Feature().v};
    } else if (in.X().v == 1) {
        const auto block_size = GetTileSize(params);
        if (params.is_shape_agnostic) {
            gws = {in.X().v, CeilDiv(in.Y().v, block_size), in.Batch().v * Align(in.Feature().v, block_size)};
        } else {
            gws = {in.X().v, in.Y().v / block_size, in.Batch().v * in.Feature().v};
        }
    } else {
        auto block_size = GetTileSize(params);
        if (Is3DTranspose(params)) {
            gws = {in.X().v / block_size, in.Y().v / GetFeatureBlockSize(params), (in.Batch().v * in.Feature().v)};
        } else {
            gws = {in.X().v / block_size, in.Y().v, (in.Batch().v * in.Feature().v)};
        }
    }
    return gws;
}

CommonDispatchData PermuteKernel_f_y_axes::SetDefault(const permute_params& params) const {
    CommonDispatchData dispatchData;
    if (!IsSimpleMemCopyOperation(params) && params.has_dynamic_tensors()) {
        // Non-copy shape-agnostic kernels get dispatch data from the runtime shapes.
        return dispatchData;
    }
    if (IsSimpleMemCopyOperation(params)) {
        const auto& in = params.inputs[0];
        const auto& out = params.outputs[0];
        const size_t x_blocks = in.X().v / GetSimpleMemCopyVecSize(params);
        if (in.is_dynamic() || out.is_dynamic() || in.Y().v == 0 || in.Feature().v == 0 || in.Batch().v == 0) {
            dispatchData.gws = {x_blocks, 1, 1};
            dispatchData.lws = {1, 1, 1};
            return dispatchData;
        }
        dispatchData.gws = {x_blocks, in.Y().v, in.Batch().v * in.Feature().v};
        if (dispatchData.gws[0] >= 16 && (dispatchData.gws[0] % 16 == 0) && params.engineInfo.maxWorkGroupSize >= 16) {
            const size_t max_lws = std::min<size_t>(256, params.engineInfo.maxWorkGroupSize);
            const size_t lws0 = (dispatchData.gws[0] % 32 == 0 && 32 <= max_lws) ? 32 : 16;
            const size_t max_lws1 = std::min<size_t>(16, max_lws / lws0);
            size_t lws1 = 1;
            for (size_t d = max_lws1; d >= 2; --d) {
                if (dispatchData.gws[1] % d == 0) {
                    lws1 = d;
                    break;
                }
            }
            const size_t max_lws2 = std::min<size_t>(8, max_lws / (lws0 * lws1));
            size_t lws2 = 1;
            for (size_t d = max_lws2; d >= 2; --d) {
                if (dispatchData.gws[2] % d == 0) {
                    lws2 = d;
                    break;
                }
            }
            dispatchData.lws = {lws0, lws1, lws2};
        } else {
            auto in_layout = in.GetLayout();
            auto out_layout = out.GetLayout();
            const std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {{Tensor::DataChannelName::X},
                                                                                   {Tensor::DataChannelName::Y},
                                                                                   {Tensor::DataChannelName::FEATURE, Tensor::DataChannelName::BATCH}};
            dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo, in_layout, out_layout, dims_by_gws);
        }
    } else {
        dispatchData.gws = GetGWS(params);
        if (Is3DTranspose(params)) {
            dispatchData.lws = {1, 1, GetFeatureBlockSize(params)};
        } else {
            dispatchData.lws = {1, 1, GetTileSize(params)};
        }
    }
    return dispatchData;
}

bool PermuteKernel_f_y_axes::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto is_swapping_f_with_y = [](const std::vector<uint16_t>& order) {
        // Target transform: Swap feature with y
        // IE order:    0 2 1 3 => bfyx -> byfx
        // cldnn order: 0 3 2 1 => bfxy -> byxf
        if (order.size() != 4) {
            return false;
        }
        return order[0] == 0 && order[1] == 3 && order[2] == 2 && order[3] == 1;
    };

    const auto& params = dynamic_cast<const permute_params&>(p);
    const auto& in = params.inputs[0];
    const auto in_layout = in.GetLayout();
    const auto& out = params.outputs[0];
    const auto& out_layout = out.GetLayout();

    if (params.is_shape_agnostic) {
        // Planar layout only. X must be static: it selects the tile transpose (x == 1) or the copy along X (x > 1).
        if (in_layout != DataLayout::bfyx || out_layout != DataLayout::bfyx || in.X().is_dynamic) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (in.X().v > 1 && GetDivisor(in.X().v) == 1) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (!is_swapping_f_with_y(params.order)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        const auto has_x_padding = [](const DataTensor& t) {
            return t.X().pad.is_dynamic || t.X().pad.Total() != 0;
        };
        if (in.X().v == 1 && (has_x_padding(in) || has_x_padding(out))) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        const bool vec_axis_is_y = in.X().v == 1;
        for (const auto& fused_op : params.fused_ops) {
            for (const auto& tensor : fused_op.tensors) {
                if ((vec_axis_is_y ? tensor.Y() : tensor.X()).is_dynamic) {
                    DO_NOT_USE_THIS_KERNEL(p.layerID);
                }
            }
        }
        return true;
    }

    if (!is_swapping_f_with_y(params.order)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (in_layout != out_layout) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (IsSimpleMemCopyOperation(params)) {
        if (in.X().v != out.X().v || GetDivisor(in.X().v) == 1) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (in.X().pitch != 1 || out.X().pitch != 1 || in.X().pad.before != 0 || in.X().pad.after != 0 || in.X().pad.is_dynamic || out.X().pad.before != 0 ||
            out.X().pad.after != 0 || out.X().pad.is_dynamic) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        return true;
    }

    if (params.has_dynamic_tensors()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto feature_div = GetDivisor(in.Feature().v);
    const auto y_div = GetDivisor(in.Y().v);
    if (feature_div == 1 || y_div == 1) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (in.X().v > 1 && GetDivisor(in.X().v) == 1) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    // Accept only supported blocked layouts and SIMD sizes.
    if (!SimpleLayout(in_layout)) {
        const auto feature_block_size = GetFeatureBlockSize(params);
        const auto tile_size = GetTileSize(params);
        const auto subgroup_size = Is3DTranspose(params) ? feature_block_size : tile_size;
        if (!IsSIMDSizeSupported(params.engineInfo, subgroup_size) ||
              (in_layout != DataLayout::b_fs_yx_fsv32 && in_layout != DataLayout::b_fs_yx_fsv16)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    return true;
}

KernelsPriority PermuteKernel_f_y_axes::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_3;
}
}  // namespace kernel_selector
