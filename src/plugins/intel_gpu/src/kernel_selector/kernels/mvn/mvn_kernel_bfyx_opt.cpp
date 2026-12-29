// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mvn_kernel_bfyx_opt.h"
#include "kernel_selector_utils.h"

#include <algorithm>
#include <iterator>
#include <vector>
#include <string>

#include "dynamic_quantize/dynamic_quantize_kernel_params.h"

namespace {
std::vector<kernel_selector::fused_operation_desc>::const_iterator get_dq_it(const kernel_selector::mvn_params& params) {
    return std::find_if(params.fused_ops.begin(), params.fused_ops.end(), [](const kernel_selector::fused_operation_desc& f) {
        return f.GetType() == kernel_selector::KernelType::DYNAMIC_QUANTIZE;
    });
}

bool has_dynamic_quantize_post_op(const kernel_selector::mvn_params& params) {
    return get_dq_it(params) != params.fused_ops.end();
}

kernel_selector::Datatype get_last_post_op_dtype(const kernel_selector::base_params& params,
                                                 kernel_selector::Datatype fallback_dt) {
    auto dt = fallback_dt;
    for (const auto& fused_op : params.fused_ops) {
        if (fused_op.GetType() == kernel_selector::KernelType::REORDER ||
            fused_op.GetType() == kernel_selector::KernelType::DYNAMIC_QUANTIZE) {
            continue;
        }
        dt = fused_op.output_tensors[0].GetDType();
    }
    return dt;
}

// Quantization block length along the innermost (normalized) axis.
size_t get_quant_group_size(const kernel_selector::mvn_params& params) {
    const auto& dq = *get_dq_it(params);
    const auto& dq_params = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*dq.op_params);
    return dq_params.attrs.group_sizes.back();
}

// The (elements one work group normalizes, number of work groups) split, same as SetDefault.
std::pair<size_t, size_t> get_data_set_split(const kernel_selector::mvn_params& params) {
    const auto& input = params.inputs[0];
    const size_t spatial_size = input.X().v * input.Y().v * input.Z().v;
    if (params.mvnMode == kernel_selector::MVNMode::WITHIN_CHANNELS) {
        return {spatial_size, input.Batch().v * input.Feature().v};
    }
    return {spatial_size * input.Feature().v, input.Batch().v};
}

// The normalization reduction needs two local-memory elements per work item.
size_t get_max_lws(const kernel_selector::mvn_params& params) {
    const auto local_mem_per_wi = 2 * BytesPerElement(params.inputs[0].GetDType());
    return std::min(params.engineInfo.maxWorkGroupSize, params.engineInfo.maxLocalMemSize / local_mem_per_wi);
}

// Fused quantize split: a sub group owns whole blocks, values stay in registers.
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

}  // namespace

namespace kernel_selector {
namespace {
// Cap on the per-work-item slice held in registers; a larger private array risks spilling
// to scratch, which would cost more than the passes it saves.
constexpr size_t kMaxCachedIters = 8;
constexpr size_t kMaxScalarRegCacheIters = 16;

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

struct ScalarRegCacheConfig {
    bool enabled = false;
    size_t data_set_size = 0;
    size_t lws0 = 1;
    size_t max_iters = 1;
};

// Dynamic shapes with a static data set run on a fixed work group size which caches its slice of the data set in registers.
ScalarRegCacheConfig GetScalarRegCacheConfig(const mvn_params& params) {
    ScalarRegCacheConfig cfg;
    if (!params.has_dynamic_tensors() || has_dynamic_quantize_post_op(params) || params.inputs.empty() || params.outputs.empty()) {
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

    const size_t max_lws = get_max_lws(params);
    if (max_lws == 0) {
        return cfg;
    }

    size_t lws0 = 1;
    size_t items_num = 0;
    ComputeLwsAndItems(params, data_set_size, max_lws, lws0, items_num);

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

MVNKernelBfyxOpt::Parent::DispatchData MVNKernelBfyxOpt::SetDefault(const mvn_params& params) const {
    const auto cfg = GetScalarRegCacheConfig(params);
    if (cfg.enabled) {
        DispatchData dispatchData;
        const auto& input = params.inputs[0];
        dispatchData.maxSlmSize = get_max_lws(params);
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

    DispatchData dispatchData;

    const auto& input = params.inputs[0];

    // Combining device execution and local memory restrictions to compute maximum possible LWS.
    auto max_lws = get_max_lws(params);
    dispatchData.maxSlmSize = max_lws;
    if (!params.has_dynamic_tensors()) {
        if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
            dispatchData.dataSetSize = input.X().v * input.Y().v * input.Z().v;
            dispatchData.dataSetsCount = input.Batch().v * input.Feature().v;
        } else {
            dispatchData.dataSetSize = input.X().v * input.Y().v * input.Z().v * input.Feature().v;
            dispatchData.dataSetsCount = input.Batch().v;
        }

        // start with 1 thread per data set
        dispatchData.gws[0] = 1;
        dispatchData.gws[1] = dispatchData.dataSetsCount;
        dispatchData.gws[2] = 1;
        dispatchData.itemsNum = dispatchData.dataSetSize;

        dispatchData.lws[0] = 1;
        dispatchData.lws[1] = 1;
        dispatchData.lws[2] = 1;

        if (has_dynamic_quantize_post_op(params)) {
            // One sub group per block: block maxes are sub group reductions, not wg barriers.
            const auto split = get_dq_split(dispatchData.dataSetSize, get_quant_group_size(params), max_lws);
            OPENVINO_ASSERT(split.items_num != 0, "[GPU] No work group layout for the fused dynamic quantize");
            dispatchData.itemsNum = split.items_num;
            dispatchData.lws[0] = split.lws;
            dispatchData.gws[0] = split.lws;
            // The blocks tile the data set exactly, so leftovers are 0.
            dispatchData.leftovers = 0;
            return dispatchData;
        }

        ComputeLwsAndItems(params, dispatchData.dataSetSize, max_lws, dispatchData.lws[0], dispatchData.itemsNum);

        dispatchData.gws[0] = dispatchData.lws[0];
        dispatchData.leftovers = dispatchData.dataSetSize % dispatchData.lws[0];
    }
    return dispatchData;
}

bool MVNKernelBfyxOpt::Validate(const Params& p) const {
    const mvn_params& params = static_cast<const mvn_params&>(p);

    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (!has_dynamic_quantize_post_op(params)) {
        return true;
    }

    const auto& dq = *get_dq_it(params);
    const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*dq.op_params).attrs;

    // Data sets must be exactly the rows the standalone dynamic_quantize would quantize.
    const size_t group_size = dq_attrs.group_sizes.back();
    const auto& [data_set_size, data_sets_count] = get_data_set_split(params);
    // The work group must own whole blocks (see get_dq_split).
    const bool has_block_layout = get_dq_split(data_set_size, group_size, get_max_lws(params)).items_num != 0;

    const auto unpadded = [](const DataTensor& t) {
        return std::all_of(t.GetDims().begin(), t.GetDims().end(), [](const auto& d) {
            return !d.pad.is_dynamic && d.pad.before == 0 && d.pad.after == 0;
        });
    };
    const auto dq_input_dt = get_last_post_op_dtype(params, params.inputs[0].GetDType());
    const bool supported = has_block_layout && dq_input_dt == params.inputs[0].GetDType() && unpadded(params.inputs[0]) && unpadded(params.outputs[0]) &&
                           (data_set_size / group_size) * data_sets_count == dq.output_tensors[1].LogicalSize() && params.mvnNormalizeVariance &&
                           !params.has_dynamic_tensors() && dq.output_tensors.size() == (dq_attrs.precomputed_reduction ? 3U : 2U) &&
                           dq_attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
                           dq_attrs.quantization_dt == ov::element::i8 && dq_attrs.scale_dt == ov::element::f16 &&
                           group_size != std::numeric_limits<uint64_t>::max() && group_size >= 32;

    if (!supported) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

void MVNKernelBfyxOpt::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const mvn_params&>(params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        // the kernel with cached values keeps the work group size it was compiled for, passed along as a scalar
        if (!kd.kernels[0].params.scalars.empty()) {
            const size_t lws0 = kd.kernels[0].params.scalars[0].v.u32;
            const auto& input = prim_params.inputs[0];
            const size_t dataSetsCount = (prim_params.mvnMode == MVNMode::WITHIN_CHANNELS) ? (input.Batch().v * input.Feature().v) : input.Batch().v;
            kd.kernels[0].params.workGroups.local = {lws0, 1, 1};
            kd.kernels[0].params.workGroups.global = {lws0, std::max<size_t>(dataSetsCount, 1), 1};
        } else {
            auto dispatchData = SetDefault(prim_params);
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
        const std::string data_set_count = params.mvnMode == MVNMode::WITHIN_CHANNELS ? toVectorMulString({dims.f(), dims.b()}) : dims.b();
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
    const auto dq_input_dt = has_dynamic_quantize ? get_last_post_op_dtype(params, params.inputs[0].GetDType()) : params.inputs[0].GetDType();
    // ACTIVATION is the type the unfused pair normalizes in, never the storage type.
    // For bf16 that is wider than the stored row, so DQ_ROUND_TO_BF16 rounds it back.
    auto activation_dt = (has_dynamic_quantize && dq_input_dt == Datatype::BF16) ? Datatype::F32 : GetActivationType(params);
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
            const size_t group_size = get_quant_group_size(params);
            const auto& dq = *get_dq_it(params);
            const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*dq.op_params).attrs;
            const size_t items_per_block = group_size / kSubgroupSize;
            jit.AddConstants({
                MakeJitConstant("HAS_DYNAMIC_QUANTIZE", "1"),
                MakeJitConstant("OUTPUT1", dq.output_tensors[1]),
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
                jit.AddConstants({MakeJitConstant("DQ_ROUND_TO_BF16", "1")});
            }
            // Precomputed reduction feeds the FC path's weight zero-point compensation.
            if (dq_attrs.precomputed_reduction) {
                OPENVINO_ASSERT(dq.output_tensors.size() == 3,
                                "Fused dynamic quantize with precomputed reduction is expected to have 3 outputs");
                jit.AddConstants({
                    MakeJitConstant("GENERATE_PRECOMPUTED_REDUCTION", "1"),
                    MakeJitConstant("OUTPUT2", dq.output_tensors[2]),
                });
            }
        }
    }

    return jit;
}

KernelsData MVNKernelBfyxOpt::GetKernelsData(const Params& params) const {
    auto kernels_data = GetCommonKernelsData(params);

    // Extra DQ outputs must be in the arg descriptor, else CL_INVALID_KERNEL_ARGS at launch.
    const bool has_dynamic_quantize = !kernels_data.empty() && !kernels_data[0].kernels.empty() &&
                                      has_dynamic_quantize_post_op(static_cast<const mvn_params&>(params));
    if (has_dynamic_quantize) {
        const auto& dq = *get_dq_it(static_cast<const mvn_params&>(params));
        const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*dq.op_params).attrs;
        auto& arguments = kernels_data[0].kernels[0].params.arguments;
        auto output_it = std::find_if(arguments.begin(), arguments.end(), [](const ArgumentDescriptor& arg) {
            return arg.t == ArgumentDescriptor::Types::OUTPUT;
        });
        OPENVINO_ASSERT(output_it != arguments.end(), "[GPU] Missing output argument for fused dynamic quantize");
        output_it = arguments.insert(std::next(output_it), {ArgumentDescriptor::Types::OUTPUT, 1});
        if (dq_attrs.precomputed_reduction) {
            arguments.insert(std::next(output_it), {ArgumentDescriptor::Types::OUTPUT, 2});
        }
    }

    const auto cfg = GetScalarRegCacheConfig(static_cast<const mvn_params&>(params));
    if (cfg.enabled && !kernels_data.empty() && !kernels_data[0].kernels.empty()) {
        ScalarDescriptor scalar;
        scalar.t = ScalarDescriptor::Types::UINT32;
        scalar.v.u32 = static_cast<uint32_t>(cfg.lws0);
        kernels_data[0].kernels[0].params.scalars.push_back(scalar);
    }

    return kernels_data;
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
