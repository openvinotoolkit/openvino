// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mvn_kernel_bfyx_opt.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

#include "dynamic_quantize/dynamic_quantize_kernel_params.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {
namespace {
// Cap on the per-work-item slice held in registers on the static path; a larger private array
// risks spilling to scratch, which would cost more than the passes it saves.
constexpr size_t kMaxCachedIters = 8;
constexpr size_t kMaxScalarRegCacheIters = 16;

enum class MvnDqMode { NONE = 0, INT8_GS128 = 1, INT8_PER_TOKEN = 2 };

std::vector<fused_operation_desc>::const_iterator get_dq_it(const mvn_params& params) {
    return std::find_if(params.fused_ops.begin(), params.fused_ops.end(), [](const fused_operation_desc& f) {
        return f.GetType() == KernelType::DYNAMIC_QUANTIZE;
    });
}

bool has_dynamic_quantize_post_op(const mvn_params& params) {
    return get_dq_it(params) != params.fused_ops.end();
}

MvnDqMode get_mvn_dq_mode(const mvn_params& params) {
    const auto dq_it = get_dq_it(params);
    if (dq_it == params.fused_ops.end() || std::next(dq_it) != params.fused_ops.end()) {
        return MvnDqMode::NONE;
    }
    const auto dq_p = dq_it->GetOpParams<dynamic_quantize_fuse_params>();
    if (dq_p == nullptr) {
        return MvnDqMode::NONE;
    }
    const auto& attrs = dq_p->attrs;
    if (attrs.quantization_dt != ov::element::i8 || attrs.scale_dt != ov::element::f16 ||
        attrs.quantization_type != ov::op::internal::DynamicQuantize::QuantizationType::Symmetric ||
        attrs.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar || attrs.group_sizes.empty() ||
        !std::all_of(attrs.group_sizes.begin(), attrs.group_sizes.end() - 1, [](uint64_t g) {
            return g == 1;
        })) {
        return MvnDqMode::NONE;
    }
    const uint64_t gs = attrs.group_sizes.back();
    if (gs == 128 && (!attrs.precomputed_reduction || attrs.precomputed_reduction_dt == ov::element::i32)) {
        return MvnDqMode::INT8_GS128;
    }
    if (gs == UINT64_MAX && !attrs.precomputed_reduction) {
        return MvnDqMode::INT8_PER_TOKEN;
    }
    return MvnDqMode::NONE;
}

bool is_valid_mvn_int8_dq(const mvn_params& params) {
    return get_mvn_dq_mode(params) != MvnDqMode::NONE;
}

bool HasAnyPaddingOrOffset(const DataTensor& tensor) {
    if (tensor.PitchesDifferFromLogicalDims() || tensor.has_dynamic_pad() || tensor.GetFirstElementOffset() != 0 || tensor.GetViewOffset() != 0) {
        return true;
    }
    for (const auto& d : tensor.GetDims()) {
        if (d.pad.before != 0 || d.pad.after != 0) {
            return true;
        }
    }
    return false;
}

bool GetStaticDataSetSize(const mvn_params& params, size_t& static_data_set_size) {
    const auto& in = params.inputs[0];
    if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
        if (!in.X().is_dynamic && !in.Y().is_dynamic && !in.Z().is_dynamic) {
            static_data_set_size = in.X().v * in.Y().v * in.Z().v;
            return true;
        }
        return false;
    }
    if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
        if (!in.X().is_dynamic && !in.Y().is_dynamic && !in.Z().is_dynamic && !in.Feature().is_dynamic) {
            static_data_set_size = in.X().v * in.Y().v * in.Z().v * in.Feature().v;
            return true;
        }
        return false;
    }
    return false;
}

size_t ComputeMaxLws(const mvn_params& params) {
    // We have two units of data per work item in current implementation.
    const auto local_mem_per_wi = 2 * BytesPerElement(params.inputs[0].GetDType());
    // Combining device execution and local memory restrictions to compute maximum possible LWS.
    return std::min(params.engineInfo.maxWorkGroupSize, params.engineInfo.maxLocalMemSize / local_mem_per_wi);
}

void ComputeLwsAndItems(const mvn_params& params, size_t data_set_size, size_t max_lws, size_t& lws0, size_t& items_num) {
    items_num = data_set_size;
    lws0 = 1;
    // Compute maximum possible LWS that does not exceed device capabilities and optimizes number of global memory
    // reads.
    // WA: itemsNum value has been adjusted less than or equal to 8 to increase the number of work items.
    while ((items_num > 8 || lws0 < items_num) && (2 * lws0 <= max_lws)) {
        lws0 *= 2;
        items_num /= 2;
    }

    // One loop iteration of the kernel stores lws[0] contiguous output elements. When that spans less than a
    // cache line the store is a partial write, which costs extra read-modify-write traffic. It shows up most
    // clearly when a fused quantize narrows the output to 1 byte per element while the input stays at 2:
    // a 256-element data set picks lws[0]=32 above, i.e. a 32-byte store into a 64-byte line.
    // Keep doubling the work group until an iteration covers a full line. This can only raise lws[0], so
    // data sets that already store a full line or more keep their previous dispatch.
    const size_t bytes_per_cache_line = 64;
    const size_t output_elem_size = BytesPerElement(params.outputs[0].GetDType());
    while (lws0 * output_elem_size < bytes_per_cache_line && 2 * lws0 <= std::min<uint64_t>(max_lws, data_set_size)) {
        lws0 *= 2;
        items_num /= 2;
    }
}

// Static symmetric int8 DQ with a fixed block size runs on the sub group block layout. Per-token DQ, and gs=128 DQ of a
// node with dynamic shapes, run on the scalar register cache layout, which also handles the decode skip.
bool uses_block_dq(const mvn_params& params) {
    if (!has_dynamic_quantize_post_op(params)) {
        return false;
    }
    const auto dq_p = get_dq_it(params)->GetOpParams<dynamic_quantize_fuse_params>();
    if (dq_p == nullptr || dq_p->attrs.group_sizes.empty()) {
        return false;
    }
    const uint64_t gs = dq_p->attrs.group_sizes.back();
    if (gs == UINT64_MAX) {
        return false;
    }
    return gs != 128 || !(params.has_dynamic_tensors() || params.dq_dynamic_node);
}

// Block layout: a sub group owns whole blocks, values stay in registers.
struct DqSplit {
    size_t items_num = 0;
    size_t lws = 0;
    size_t blocks_per_subgroup = 0;
};

constexpr size_t kSubgroupSize = 16;
// Upper bound of the per-work-item register cache.
constexpr size_t kMaxItemsNum = 64;

DqSplit get_dq_split(size_t data_set_size, size_t group_size, size_t max_lws) {
    if (group_size == 0 || group_size % kSubgroupSize != 0 || data_set_size % group_size != 0) {
        return {};
    }

    const size_t blocks = data_set_size / group_size;
    const size_t items_per_block = group_size / kSubgroupSize;
    // Prefer one block per sub group; grow only if that many sub groups won't fit a work group.
    for (size_t blocks_per_subgroup = 1; blocks_per_subgroup <= blocks; ++blocks_per_subgroup) {
        if (blocks % blocks_per_subgroup != 0) {
            continue;
        }
        const size_t lws = (blocks / blocks_per_subgroup) * kSubgroupSize;
        const size_t items_num = blocks_per_subgroup * items_per_block;
        if (lws > max_lws || items_num > kMaxItemsNum) {
            continue;
        }
        return {items_num, lws, blocks_per_subgroup};
    }
    return {};
}

uint64_t get_quant_group_size(const mvn_params& params) {
    return get_dq_it(params)->GetOpParams<dynamic_quantize_fuse_params>()->attrs.group_sizes.back();
}

Datatype get_last_post_op_dtype(const mvn_params& params) {
    auto dt = params.inputs[0].GetDType();
    for (const auto& fused_op : params.fused_ops) {
        if (fused_op.GetType() == KernelType::REORDER || fused_op.GetType() == KernelType::DYNAMIC_QUANTIZE) {
            continue;
        }
        dt = fused_op.output_tensors[0].GetDType();
    }
    return dt;
}

struct ScalarRegCacheConfig {
    bool enabled = false;
    size_t data_set_size = 0;
    size_t lws0 = 1;
    size_t max_iters = 1;
};

ScalarRegCacheConfig GetScalarRegCacheConfig(const mvn_params& params) {
    ScalarRegCacheConfig cfg;
    const bool has_dq = has_dynamic_quantize_post_op(params);
    // Preserve MVN_CACHE_ITERS for unfused static MVN while enabling scalar caching for dynamic and fused-DQ paths.
    if ((!params.has_dynamic_tensors() && !has_dq) || params.inputs.empty() || params.outputs.empty() || uses_block_dq(params)) {
        return cfg;
    }

    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    if ((in.GetLayout() != DataLayout::bfyx && in.GetLayout() != DataLayout::bfzyx) || in.GetLayout() != out.GetLayout()) {
        return cfg;
    }

    const auto in_dt = in.GetDType();
    if (in_dt != Datatype::F16 && in_dt != Datatype::BF16 && in_dt != Datatype::F32) {
        return cfg;
    }

    if (HasAnyPaddingOrOffset(in) || HasAnyPaddingOrOffset(out)) {
        return cfg;
    }

    size_t data_set_size = 0;
    if (!GetStaticDataSetSize(params, data_set_size) || data_set_size == 0) {
        return cfg;
    }

    const size_t max_lws = ComputeMaxLws(params);
    if (max_lws == 0) {
        return cfg;
    }

    if (has_dq) {
        const auto dq_mode = get_mvn_dq_mode(params);
        if (dq_mode == MvnDqMode::NONE || !params.engineInfo.supports_work_group_collective_functions || max_lws < 128 || data_set_size < 128 ||
            (data_set_size % 128) != 0) {
            return cfg;
        }
        if (std::any_of(params.outputs.begin(), params.outputs.end(), [](const DataTensor& t) {
                return HasAnyPaddingOrOffset(t);
            })) {
            return cfg;
        }
        const size_t lws0 = (dq_mode == MvnDqMode::INT8_PER_TOKEN && (data_set_size % 256) == 0 && max_lws >= 256) ? 256 : 128;
        const size_t max_iters = data_set_size / lws0;
        if (max_iters < 1 || max_iters > 64) {
            return cfg;
        }
        cfg.enabled = true;
        cfg.data_set_size = data_set_size;
        cfg.lws0 = lws0;
        cfg.max_iters = max_iters;
        return cfg;
    }

    size_t lws0 = 1;
    size_t items_num = 0;
    ComputeLwsAndItems(params, data_set_size, max_lws, lws0, items_num);
    if (lws0 == 0) {
        return cfg;
    }

    const size_t max_iters = (data_set_size + lws0 - 1) / lws0;
    if (max_iters < 1 || max_iters > kMaxScalarRegCacheIters) {
        return cfg;
    }

    cfg.enabled = true;
    cfg.data_set_size = data_set_size;
    cfg.lws0 = lws0;
    cfg.max_iters = max_iters;
    return cfg;
}
bool is_valid_block_dq(const mvn_params& params) {
    if (params.has_dynamic_tensors() || !params.mvnNormalizeVariance) {
        return false;
    }
    const auto& dq = *get_dq_it(params);
    const auto& attrs = dq.GetOpParams<dynamic_quantize_fuse_params>()->attrs;
    const size_t group_size = attrs.group_sizes.back();
    size_t data_set_size = 0;
    if (!GetStaticDataSetSize(params, data_set_size)) {
        return false;
    }
    const auto& input = params.inputs[0];
    const size_t data_sets_count = params.mvnMode == MVNMode::WITHIN_CHANNELS ? input.Batch().v * input.Feature().v : input.Batch().v;
    // The work group must own whole blocks, and a data set must be exactly the row the standalone quantize reads.
    return group_size >= 32 && get_dq_split(data_set_size, group_size, ComputeMaxLws(params)).items_num != 0 &&
           get_last_post_op_dtype(params) == input.GetDType() && !HasAnyPaddingOrOffset(input) && !HasAnyPaddingOrOffset(params.outputs[0]) &&
           dq.output_tensors.size() == (attrs.precomputed_reduction ? 3U : 2U) &&
           (data_set_size / group_size) * data_sets_count == dq.output_tensors[1].LogicalSize() &&
           attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric && attrs.quantization_dt == ov::element::i8 &&
           attrs.scale_dt == ov::element::f16;
}
}  // namespace

ParamsKey MVNKernelBfyxOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableMVNMode(MVNMode::WITHIN_CHANNELS);
    k.EnableMVNMode(MVNMode::ACROSS_CHANNELS);
    k.EnableMVNNormalizeVariance();
    k.EnableDynamicShapesSupport();
    return k;
}

bool MVNKernelBfyxOpt::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& params = static_cast<const mvn_params&>(p);
    if (has_dynamic_quantize_post_op(params)) {
        const bool supported = uses_block_dq(params) ? is_valid_block_dq(params) : is_valid_mvn_int8_dq(params) && GetScalarRegCacheConfig(params).enabled;
        if (!supported) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    } else if (!params.outputs.empty() && params.outputs[0].GetDType() == Datatype::INT32) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

MVNKernelBfyxOpt::Parent::DispatchData MVNKernelBfyxOpt::SetDefaultScalars(const mvn_params& params) const {
    DispatchData dispatchData;

    const auto& input = params.inputs[0];
    const auto max_lws = ComputeMaxLws(params);
    dispatchData.maxSlmSize = max_lws;
    if (!params.has_dynamic_tensors()) {
        if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
            dispatchData.dataSetSize = input.X().v * input.Y().v * input.Z().v;
            dispatchData.dataSetsCount = input.Batch().v * input.Feature().v;
        } else {
            dispatchData.dataSetSize = input.X().v * input.Y().v * input.Z().v * input.Feature().v;
            dispatchData.dataSetsCount = input.Batch().v;
        }

        if (uses_block_dq(params)) {
            // One sub group per block: block maxes are sub group reductions, not work group barriers.
            const auto split = get_dq_split(dispatchData.dataSetSize, get_quant_group_size(params), max_lws);
            OPENVINO_ASSERT(split.items_num != 0, "[GPU] No work group layout for the fused dynamic quantize");
            dispatchData.itemsNum = split.items_num;
            dispatchData.lws = {split.lws, 1, 1};
            dispatchData.gws = {split.lws, dispatchData.dataSetsCount, 1};
            // The blocks tile the data set exactly.
            dispatchData.leftovers = 0;
            return dispatchData;
        }

        size_t lws0 = 1;
        size_t items_num = dispatchData.dataSetSize;
        ComputeLwsAndItems(params, dispatchData.dataSetSize, max_lws, lws0, items_num);

        dispatchData.itemsNum = items_num;
        dispatchData.lws = {lws0, 1, 1};
        dispatchData.gws = {lws0, dispatchData.dataSetsCount, 1};
        dispatchData.leftovers = dispatchData.dataSetSize % lws0;
    }
    return dispatchData;
}

MVNKernelBfyxOpt::Parent::DispatchData MVNKernelBfyxOpt::SetDefault(const mvn_params& params) const {
    const auto cfg = GetScalarRegCacheConfig(params);
    if (cfg.enabled) {
        DispatchData dispatchData;
        const auto& input = params.inputs[0];
        dispatchData.maxSlmSize = ComputeMaxLws(params);
        dispatchData.dataSetSize = cfg.data_set_size;
        if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
            dispatchData.dataSetsCount = (!input.Batch().is_dynamic && !input.Feature().is_dynamic) ? (input.Batch().v * input.Feature().v) : 0;
        } else {
            dispatchData.dataSetsCount = (!input.Batch().is_dynamic) ? input.Batch().v : 0;
        }
        dispatchData.itemsNum = cfg.data_set_size / cfg.lws0;
        dispatchData.leftovers = cfg.data_set_size % cfg.lws0;
        dispatchData.lws = {cfg.lws0, 1, 1};
        dispatchData.gws = {cfg.lws0, std::max<size_t>(dispatchData.dataSetsCount, 1), 1};
        return dispatchData;
    }
    return SetDefaultScalars(params);
}

void MVNKernelBfyxOpt::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const mvn_params&>(params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        const bool use_scalar_reg_cache = !kd.kernels[0].params.scalars.empty();
        if (use_scalar_reg_cache) {
            const size_t lws0 = kd.kernels[0].params.scalars[0].v.u32;
            const auto& input = prim_params.inputs[0];
            const size_t dataSetsCount = (prim_params.mvnMode == MVNMode::WITHIN_CHANNELS) ? (input.Batch().v * input.Feature().v) : input.Batch().v;
            kd.kernels[0].params.workGroups.local = {lws0, 1, 1};
            kd.kernels[0].params.workGroups.global = {lws0, std::max<size_t>(dataSetsCount, 1), 1};
        } else {
            auto dispatchData = SetDefaultScalars(prim_params);
            kd.kernels[0].params.workGroups.global = dispatchData.gws;
            kd.kernels[0].params.workGroups.local = dispatchData.lws;
        }
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

JitConstants MVNKernelBfyxOpt::GetJitConstants(const mvn_params& params, MVNKernelBase::DispatchData dispatchData) const {
    auto jit = MVNKernelBase::GetJitConstants(params, dispatchData);
    const auto cfg = GetScalarRegCacheConfig(params);

    if (cfg.enabled) {
        const auto& input = params.inputs[0];
        DimensionAccessHelperJit dims(input);
        std::string data_set_count;
        if (params.has_dynamic_tensors()) {
            if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                data_set_count = toVectorMulString({dims.f(), dims.b()});
            } else {
                data_set_count = dims.b();
            }
        } else {
            data_set_count = std::to_string(dispatchData.dataSetsCount);
        }
        jit.AddConstants({
            MakeJitConstant("MVN_SCALAR_REG_CACHE", 1),
            MakeJitConstant("MVN_MAX_ITERS", cfg.max_iters),
            MakeJitConstant("LWS", cfg.lws0),
            MakeJitConstant("DATA_SET_SIZE", cfg.data_set_size),
            MakeJitConstant("DATA_SETS_COUNT", data_set_count),
        });
    } else if (params.has_dynamic_tensors()) {
        const auto& input = params.inputs[0];
        DimensionAccessHelperJit dims(input);
        std::string data_set_size;
        std::string data_set_count;
        if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
            data_set_size = toVectorMulString({dims.x(), dims.y(), dims.z()});
            data_set_count = toVectorMulString({dims.f(), dims.b()});
        } else {
            data_set_size = toVectorMulString({dims.x(), dims.y(), dims.z(), dims.f()});
            data_set_count = dims.b();
        }
        const std::string lws_0 = "get_local_size(0)";
        jit.AddConstants({
            MakeJitConstant("LWS", lws_0),
            MakeJitConstant("DATA_SET_SIZE", data_set_size),
            MakeJitConstant("DATA_SETS_COUNT", data_set_count),
        });
    } else {
        jit.AddConstants({
            MakeJitConstant("LWS", dispatchData.lws[0]),
            MakeJitConstant("DATA_SETS_COUNT", dispatchData.dataSetsCount),
            MakeJitConstant("DATA_SET_SIZE", dispatchData.dataSetSize),
        });
        // Hold each work item's slice of the data set in registers so the mean, variance and
        // normalize loops share one pass over global memory instead of taking three.
        const size_t iters = CeilDiv(dispatchData.dataSetSize, dispatchData.lws[0]);
        if (iters >= 1 && iters <= kMaxCachedIters) {
            jit.AddConstant(MakeJitConstant("MVN_CACHE_ITERS", iters));
        }
    }
    const bool has_dynamic_quantize = has_dynamic_quantize_post_op(params);
    auto activation_dt = GetActivationType(params);
    jit.Merge(MakeTypeJitConstants(activation_dt, "ACTIVATION"));

    if (!params.fused_ops.empty()) {
        // The fused quantize indexes the staged copy, not the loop iteration variable.
        const std::string pos = has_dynamic_quantize ? "dq_idx" : "(in_data_set_idx + iteration_in_data_set_offset)";
        std::vector<std::string> idx_order;
        if (cfg.enabled) {
            const auto& out = params.outputs[0];
            if (!out.Batch().is_dynamic && out.Batch().v == 1) {
                jit.AddConstant(MakeJitConstant("MVN_OUT_BATCH_ONE", 1));
            }
            if (params.inputs[0].GetDims().size() <= 4) {
                if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                    if (!out.X().is_dynamic && out.X().v == 1) {
                        idx_order = {"mvn_b", "mvn_f", "elem_in_ds", "0"};
                    } else if (!out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = {"mvn_b", "mvn_f", "0", "elem_in_ds"};
                    } else {
                        idx_order = {"mvn_b", "mvn_f", "(elem_in_ds / OUTPUT_SIZE_X)", "(elem_in_ds % OUTPUT_SIZE_X)"};
                    }
                } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                    if (!out.X().is_dynamic && out.X().v == 1 && !out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = {"mvn_b", "elem_in_ds", "0", "0"};
                    } else if (!out.X().is_dynamic && out.X().v == 1) {
                        idx_order = {"mvn_b", "(elem_in_ds / OUTPUT_SIZE_Y)", "(elem_in_ds % OUTPUT_SIZE_Y)", "0"};
                    } else if (!out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = {"mvn_b", "(elem_in_ds / OUTPUT_SIZE_X)", "0", "(elem_in_ds % OUTPUT_SIZE_X)"};
                    } else {
                        idx_order = {"mvn_b",
                                     "(elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                                     "((elem_in_ds / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y)",
                                     "(elem_in_ds % OUTPUT_SIZE_X)"};
                    }
                }
            } else if (params.inputs[0].GetDims().size() == 5) {
                if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                    if (!out.X().is_dynamic && out.X().v == 1 && !out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = {"mvn_b", "mvn_f", "elem_in_ds", "0", "0"};
                    } else if (!out.Y().is_dynamic && out.Y().v == 1 && !out.Z().is_dynamic && out.Z().v == 1) {
                        idx_order = {"mvn_b", "mvn_f", "0", "0", "elem_in_ds"};
                    } else {
                        idx_order = {"mvn_b",
                                     "mvn_f",
                                     "(elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                                     "((elem_in_ds / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y)",
                                     "(elem_in_ds % OUTPUT_SIZE_X)"};
                    }
                } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                    idx_order = {"mvn_b",
                                 "(elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z))",
                                 "((elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y)) % OUTPUT_SIZE_Z)",
                                 "((elem_in_ds / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y)",
                                 "(elem_in_ds % OUTPUT_SIZE_X)"};
                }
            }
        } else if (params.inputs[0].GetDims().size() <= 4) {
            if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                idx_order = { "(data_set_idx / OUTPUT_FEATURE_NUM)",
                              "(data_set_idx % OUTPUT_FEATURE_NUM)",
                              "(" + pos + " / OUTPUT_SIZE_X)",
                              "(" + pos + " % OUTPUT_SIZE_X)" };
            } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                idx_order = { "data_set_idx",
                              "(" + pos + " / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                              "(" + pos + " / OUTPUT_SIZE_X % OUTPUT_SIZE_Y)",
                              "(" + pos + " % OUTPUT_SIZE_X)" };
            }
        } else if (params.inputs[0].GetDims().size() == 5) {
            if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                idx_order = { "(data_set_idx / OUTPUT_FEATURE_NUM)",
                              "(data_set_idx % OUTPUT_FEATURE_NUM)",
                              "(" + pos + " / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                              "(" + pos + " / OUTPUT_SIZE_X % OUTPUT_SIZE_Y)",
                              "(" + pos + " % OUTPUT_SIZE_X)" };
            } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                idx_order = { "data_set_idx",
                              "(" + pos + " / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z))",
                              "(" + pos + " / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y) % OUTPUT_SIZE_Z)",
                              "(" + pos + " / OUTPUT_SIZE_X % OUTPUT_SIZE_Y)",
                              "(" + pos + " % OUTPUT_SIZE_X)" };
            }
        }

        auto boundary_check = BoundaryCheck::DISABLED;
        if (params.has_dynamic_tensors()) {
            boundary_check = BoundaryCheck::ENABLED;
        } else {
            for (const auto& fused_op : params.fused_ops) {
                if (fused_op.GetType() == KernelType::DYNAMIC_QUANTIZE) {
                    continue;
                }
                OPENVINO_ASSERT(fused_op.output_tensors.size() == 1, "Design changed to allow multiple layouts, this path is not expected to be impacted.");
                if (!fused_op.output_tensors[0].SameDims(params.outputs[0]) ||
                    std::any_of(fused_op.tensors.begin(), fused_op.tensors.end(), [&](const DataTensor& t) {
                        return !t.SameDims(params.inputs[0]);
                    })) {
                    boundary_check = BoundaryCheck::ENABLED;
                    break;
                }
            }
        }
        auto conf = FusedOpsConfiguration("", idx_order, "result", activation_dt, 1, LoadType::LT_UNALIGNED, boundary_check);

        // The quantize stays in the list: it stops MakeFusedOpsJitConstants converting to i8.
        jit.Merge(MakeFusedOpsJitConstants(params, { conf }));
        if (has_dynamic_quantize) {
            const auto dq_mode = get_mvn_dq_mode(params);
            const auto dq_it = get_dq_it(params);
            const auto dq_p = dq_it->GetOpParams<dynamic_quantize_fuse_params>();
            const auto& attrs = dq_p->attrs;
            jit.AddConstant(MakeJitConstant("HAS_DYNAMIC_QUANTIZE", 1));
            jit.AddConstant(MakeJitConstant("DQ_INT8_GS128", dq_mode == MvnDqMode::INT8_GS128 ? 1 : 0));
            jit.AddConstant(MakeJitConstant("DQ_INT8_PER_TOKEN", dq_mode == MvnDqMode::INT8_PER_TOKEN ? 1 : 0));
            if (params.outputs.size() < 2 && dq_it->output_tensors.size() >= 2) {
                jit.AddConstant(MakeJitConstant("OUTPUT1", dq_it->output_tensors[1]));
            }
            const bool dq_has_precomp_reduction = attrs.precomputed_reduction && (params.outputs.size() >= 3 || dq_it->output_tensors.size() >= 3);
            if (dq_has_precomp_reduction && params.outputs.size() < 3 && dq_it->output_tensors.size() >= 3) {
                jit.AddConstant(MakeJitConstant("OUTPUT2", dq_it->output_tensors[2]));
            }
            jit.AddConstant(MakeJitConstant("DQ_HAS_PRECOMPUTED_REDUCTION", dq_has_precomp_reduction ? 1 : 0));
            jit.AddConstant(MakeJitConstant("DQ_SKIP_THRESHOLD", static_cast<size_t>(params.dq_skip_threshold)));
            jit.Merge(MakeTypeJitConstants(params.unfused_output_dt, "UNFUSED_OUTPUT"));
            if (uses_block_dq(params)) {
                const size_t group_size = attrs.group_sizes.back();
                const size_t items_per_block = group_size / kSubgroupSize;
                const auto dq_input_dt = get_last_post_op_dtype(params);
                jit.AddConstants({
                    MakeJitConstant("QUANTIZE_GROUP_SIZE", group_size),
                    MakeJitConstant("NUM_QUANT_GROUPS", dispatchData.dataSetSize / group_size),
                    MakeJitConstant("QUANT_OUTPUT_MAX", "127"),
                    // Same limit and comparison type as the standalone dynamic_quantize kernel.
                    MakeJitConstant("QUANT_INPUT_MIN_ABS", "0.003h"),
                    // A work item caches the whole blocks its sub group owns.
                    MakeJitConstant("SUB_GROUP_SIZE", kSubgroupSize),
                    MakeJitConstant("ITEMS_PER_BLOCK", items_per_block),
                    MakeJitConstant("ITEMS_NUM", dispatchData.itemsNum),
                    MakeJitConstant("BLOCKS_PER_SUB_GROUP", dispatchData.itemsNum / items_per_block),
                });
                jit.Merge(MakeTypeJitConstants(dq_input_dt, "DQ_FUSED_OUT"));
                // The unfused pair stores the row as bf16 and the quantize reads it back.
                if (dq_input_dt == Datatype::BF16) {
                    jit.AddConstant(MakeJitConstant("DQ_ROUND_TO_BF16", "1"));
                }
            }
        }
    }

    return jit;
}

KernelsData MVNKernelBfyxOpt::GetKernelsData(const Params& params) const {
    auto kds = GetCommonKernelsData(params);
    if (!kds.empty()) {
        const auto& mvn_params = static_cast<const kernel_selector::mvn_params&>(params);
        const auto cfg = GetScalarRegCacheConfig(mvn_params);
        if (cfg.enabled && !kds[0].kernels.empty()) {
            ScalarDescriptor scalar;
            scalar.t = ScalarDescriptor::Types::UINT32;
            scalar.v.u32 = static_cast<uint32_t>(cfg.lws0);
            kds[0].kernels[0].params.scalars.push_back(scalar);
        }
        GetUpdateDispatchDataFunc(kds[0]);
    }
    return kds;
}

KernelsPriority MVNKernelBfyxOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_7;
}

DeviceFeaturesKey MVNKernelBfyxOpt::get_required_device_features_key(const Params& params) const {
    DeviceFeaturesKey k;
    // Fixed-size sub groups required: the block max reduces over all sub group lanes.
    if (has_dynamic_quantize_post_op(static_cast<const mvn_params&>(params))) {
        k.requires_subgroups();
        k.requires_subgroup_reduce();
        k.requires_reqd_subgroup_size();
    }
    return k;
}
}  // namespace kernel_selector
