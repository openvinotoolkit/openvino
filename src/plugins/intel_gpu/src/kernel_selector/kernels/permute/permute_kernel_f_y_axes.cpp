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
    return params.inputs[0].X().v > 1 && params.inputs[0].GetLayout() == DataLayout::bfyx;
}

bool Is3DTranspose(const permute_params& params) {
    return params.inputs[0].X().v > 1 && params.inputs[0].GetLayout() != DataLayout::bfyx;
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
// of an in-place crop) or has a dynamic extent of 1 along the vector axis is known only at run time, so the kernel checks
// the addresses of the first and the last element and loads element by element when they do not fit. An input with a
// static extent of 1 along the vector axis is read as a scalar.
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

    if (params.inputs[0].X().v != 1) {
        if (IsSimpleMemCopyOperation(params)) {
            jit.AddConstant(MakeJitConstant("PERMUTE_SIMPLE_MEM_COPY", ""));
        }
        if (Is3DTranspose(params)) {
            jit.AddConstant(MakeJitConstant("THREE_DIM_TRANSPOSE", ""));
        }
    }

    const size_t tile_width = GetTileWidth(params);
    const size_t tile_size = GetTileSize(params);
    const size_t vector_size = IsSimpleMemCopyOperation(params) ? std::min(tile_width, static_cast<size_t>(4)): std::min(tile_size, static_cast<size_t>(4));
    const size_t j_times = IsSimpleMemCopyOperation(params) ? tile_width / vector_size : tile_size / vector_size;
    const size_t feature_block_size = GetFeatureBlockSize(params);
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
        Tensor::DataChannelName channel = (IsSimpleMemCopyOperation(params) || Is3DTranspose(params)) ? Tensor::DataChannelName::X \
                                          : Tensor::DataChannelName::Y;
        const FusedOpsConfiguration conf_vec = {"_VEC", original_output_order, "res", params.inputs[0].GetDType(), vector_size, LoadType::LT_UNALIGNED, \
                                                BoundaryCheck::ENABLED, IndexType::TENSOR_COORD, channel};
        jit.Merge(MakeFusedOpsJitConstants(params, {conf_scalar, conf_vec}));
        if (params.is_shape_agnostic) {
            jit.AddConstant(MakeJitConstant("CAN_LOAD_FUSED_VEC(b, f, y, x)", GetFusedVecLoadCondition(params, channel)));
        }
    }
    return jit;
}

static inline std::vector<size_t> GetGWS(const permute_params& params) {
    const auto& in = params.inputs[0];
    std::vector<size_t> gws;
    auto block_size = IsSimpleMemCopyOperation(params) ? GetTileWidth(params) : GetTileSize(params);
    if (params.inputs[0].X().v == 1) {
        if (params.is_shape_agnostic) {
            gws = {in.X().v, CeilDiv(in.Y().v, block_size), in.Batch().v * Align(in.Feature().v, block_size)};
        } else {
            gws = {in.X().v, in.Y().v / block_size, (in.Batch().v * in.Feature().v)};
        }
    } else {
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
    if (params.has_dynamic_tensors()) {
        // The shape-agnostic kernel gets its dispatch data from the runtime shapes (update_dispatch_data_func).
        return dispatchData;
    }
    dispatchData.gws = GetGWS(params);
    if (IsSimpleMemCopyOperation(params)) {
        auto in_layout = params.inputs[0].GetLayout();
        auto out_layout = params.outputs[0].GetLayout();
        const std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {
            {Tensor::DataChannelName::X},
            {Tensor::DataChannelName::Y},
            {Tensor::DataChannelName::FEATURE, Tensor::DataChannelName::BATCH}};
        dispatchData.lws =
            GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo, in_layout, out_layout, dims_by_gws);
    } else if (Is3DTranspose(params)) {
        dispatchData.lws = {1, 1, GetFeatureBlockSize(params)};
    } else {
        dispatchData.lws = {1, 1, GetTileSize(params)};
    }
    return dispatchData;
}

KernelsData PermuteKernel_f_y_axes::GetKernelsData(const Params& params) const {
    auto kernels_data = Parent::GetKernelsData(params);
    const auto& prim_params = static_cast<const permute_params&>(params);
    // A transpose of a single row (F or Y is 1, for example one token in decode) moves no elements. The tile with its
    // local memory only costs time then, so a second kernel applies the fused ops alone. Without fused ops the transpose
    // is usually skipped at run time (do_runtime_skip_permute).
    const auto can_be_one = [](const Tensor::Dim& dim) {
        return dim.is_dynamic || dim.v == 1;
    };
    const auto& in = prim_params.inputs[0];
    const bool can_be_single_row = can_be_one(in.Feature()) || can_be_one(in.Y());
    if (kernels_data.empty() || !params.is_shape_agnostic || in.X().v != 1 || prim_params.fused_ops.empty() || !can_be_single_row) {
        return kernels_data;
    }

    const CommonDispatchData dispatchData;
    auto cldnn_jit = GetJitConstants(prim_params, dispatchData);
    cldnn_jit.AddConstant(MakeJitConstant("SINGLE_ROW", ""));
    const auto entry_point = GetEntryPoint(kernelName, prim_params.layerID, params, 1);
    auto& kernels = kernels_data[0].kernels;
    kernels.resize(2);
    kernels[1].skip_execution = kernels[0].skip_execution;
    FillCLKernelData(kernels[1],
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     CreateJit(kernelName, cldnn_jit, entry_point),
                     entry_point,
                     "",
                     false,
                     false,
                     1,
                     GetFusedPrimitiveInputsCount(params),
                     1,
                     params.is_shape_agnostic);
    return kernels_data;
}

void PermuteKernel_f_y_axes::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kernel_data) {
        const auto& prim_params = static_cast<const permute_params&>(params);
        const auto& in = prim_params.inputs[0];
        const bool single_row = kernel_data.kernels.size() == 2 && (in.Feature().v == 1 || in.Y().v == 1);
        auto dispatchData = SetDefault(prim_params);
        if (single_row) {
            dispatchData.gws = {in.Feature().v * in.Y().v, in.Batch().v, 1};
            dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo);
        }
        for (size_t i = 0; i < kernel_data.kernels.size(); ++i) {
            auto& kernel = kernel_data.kernels[i];
            kernel.params.workGroups.global = dispatchData.gws;
            kernel.params.workGroups.local = dispatchData.lws;
            kernel.skip_execution = i != static_cast<size_t>(single_row) || KernelData::SkipKernelExecution(prim_params);
        }
    };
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
        // With x == 1 the tile reads and writes VEC_SIZE contiguous Y elements, which X padding would break.
        const auto has_x_padding = [](const DataTensor& t) {
            return t.X().pad.is_dynamic || t.X().pad.Total() != 0;
        };
        if (in.X().v == 1 && (has_x_padding(in) || has_x_padding(out))) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        // Whether a fused input broadcasts along the vector axis (Y with x == 1, X otherwise) or is padded, such as the
        // output of an in-place crop, can be known only at run time (CAN_LOAD_FUSED_VEC). With x > 1 an input that is
        // dynamic along X is still left to permute_ref, which is faster on a few rows.
        if (in.X().v > 1) {
            for (const auto& fused_op : params.fused_ops) {
                for (const auto& tensor : fused_op.tensors) {
                    if (tensor.X().is_dynamic) {
                        DO_NOT_USE_THIS_KERNEL(p.layerID);
                    }
                }
            }
        }
        return true;
    }

    const auto feature_div = GetDivisor(in.Feature().v);
    const auto y_div = GetDivisor(in.Y().v);
    if (feature_div == 1 || y_div == 1) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (in.X().v > 1 && GetDivisor(in.X().v) == 1) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (!is_swapping_f_with_y(params.order)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (in_layout != out_layout) {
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
