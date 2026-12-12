// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mvn_kernel_bfyx_opt.h"

#include <algorithm>
#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {
namespace {
// Cap on the per-work-item slice held in registers on the static path; a larger private array
// risks spilling to scratch, which would cost more than the passes it saves.
constexpr size_t kMaxCachedIters = 8;
constexpr size_t kMaxScalarRegCacheIters = 16;

bool HasAnyPaddingOrOffset(const DataTensor& tensor) {
    if (tensor.PitchesDifferFromLogicalDims() || tensor.has_dynamic_pad() || tensor.GetFirstElementOffset() != 0 ||
        tensor.GetViewOffset() != 0) {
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

void ComputeLwsAndItems(const mvn_params& params,
                        size_t data_set_size,
                        size_t max_lws,
                        size_t& lws0,
                        size_t& items_num) {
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
    while (lws0 * output_elem_size < bytes_per_cache_line &&
           2 * lws0 <= std::min<uint64_t>(max_lws, data_set_size)) {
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

ScalarRegCacheConfig GetScalarRegCacheConfig(const mvn_params& params) {
    ScalarRegCacheConfig cfg;
    if (!params.has_dynamic_tensors() || params.inputs.empty() || params.outputs.empty()) {
        return cfg;
    }

    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    if ((in.GetLayout() != DataLayout::bfyx && in.GetLayout() != DataLayout::bfzyx) ||
        in.GetLayout() != out.GetLayout()) {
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
            dispatchData.dataSetsCount = (!input.Batch().is_dynamic && !input.Feature().is_dynamic)
                                             ? (input.Batch().v * input.Feature().v)
                                             : 0;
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
            const size_t dataSetsCount = (prim_params.mvnMode == MVNMode::WITHIN_CHANNELS)
                                             ? (input.Batch().v * input.Feature().v)
                                             : input.Batch().v;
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
    auto activation_dt = GetActivationType(params);
    jit.Merge(MakeTypeJitConstants(activation_dt, "ACTIVATION"));

    if (!params.fused_ops.empty()) {
        std::vector<std::string> idx_order;
        if (cfg.enabled) {
            const auto& out = params.outputs[0];
            if (!out.Batch().is_dynamic && out.Batch().v == 1) {
                jit.AddConstant(MakeJitConstant("MVN_OUT_BATCH_ONE", 1));
            }
            if (params.inputs[0].GetDims().size() <= 4) {
                if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                    if (!out.X().is_dynamic && out.X().v == 1) {
                        idx_order = { "mvn_b", "mvn_f", "elem_in_ds", "0" };
                    } else if (!out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = { "mvn_b", "mvn_f", "0", "elem_in_ds" };
                    } else {
                        idx_order = { "mvn_b",
                                      "mvn_f",
                                      "(elem_in_ds / OUTPUT_SIZE_X)",
                                      "(elem_in_ds % OUTPUT_SIZE_X)" };
                    }
                } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                    if (!out.X().is_dynamic && out.X().v == 1 && !out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = { "mvn_b", "elem_in_ds", "0", "0" };
                    } else if (!out.X().is_dynamic && out.X().v == 1) {
                        idx_order = { "mvn_b",
                                      "(elem_in_ds / OUTPUT_SIZE_Y)",
                                      "(elem_in_ds % OUTPUT_SIZE_Y)",
                                      "0" };
                    } else if (!out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = { "mvn_b",
                                      "(elem_in_ds / OUTPUT_SIZE_X)",
                                      "0",
                                      "(elem_in_ds % OUTPUT_SIZE_X)" };
                    } else {
                        idx_order = { "mvn_b",
                                      "(elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                                      "((elem_in_ds / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y)",
                                      "(elem_in_ds % OUTPUT_SIZE_X)" };
                    }
                }
            } else if (params.inputs[0].GetDims().size() == 5) {
                if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                    if (!out.X().is_dynamic && out.X().v == 1 && !out.Y().is_dynamic && out.Y().v == 1) {
                        idx_order = { "mvn_b", "mvn_f", "elem_in_ds", "0", "0" };
                    } else if (!out.Y().is_dynamic && out.Y().v == 1 && !out.Z().is_dynamic && out.Z().v == 1) {
                        idx_order = { "mvn_b", "mvn_f", "0", "0", "elem_in_ds" };
                    } else {
                        idx_order = { "mvn_b",
                                      "mvn_f",
                                      "(elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                                      "((elem_in_ds / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y)",
                                      "(elem_in_ds % OUTPUT_SIZE_X)" };
                    }
                } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                    idx_order = { "mvn_b",
                                  "(elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z))",
                                  "((elem_in_ds / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y)) % OUTPUT_SIZE_Z)",
                                  "((elem_in_ds / OUTPUT_SIZE_X) % OUTPUT_SIZE_Y)",
                                  "(elem_in_ds % OUTPUT_SIZE_X)" };
                }
            }
        } else if (params.inputs[0].GetDims().size() <= 4) {
            if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                idx_order = { "(data_set_idx / OUTPUT_FEATURE_NUM)",
                              "(data_set_idx % OUTPUT_FEATURE_NUM)",
                              "((in_data_set_idx + iteration_in_data_set_offset) / OUTPUT_SIZE_X)",
                              "((in_data_set_idx + iteration_in_data_set_offset) % OUTPUT_SIZE_X)" };
            } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                idx_order = { "data_set_idx",
                              "((in_data_set_idx + iteration_in_data_set_offset) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                              "((in_data_set_idx + iteration_in_data_set_offset) / OUTPUT_SIZE_X % OUTPUT_SIZE_Y)",
                              "((in_data_set_idx + iteration_in_data_set_offset) % OUTPUT_SIZE_X)" };
            }
        } else if (params.inputs[0].GetDims().size() == 5) {
            if (params.mvnMode == MVNMode::WITHIN_CHANNELS) {
                idx_order = { "(data_set_idx / OUTPUT_FEATURE_NUM)",
                              "(data_set_idx % OUTPUT_FEATURE_NUM)",
                              "((in_data_set_idx + iteration_in_data_set_offset) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y))",
                              "((in_data_set_idx + iteration_in_data_set_offset) / OUTPUT_SIZE_X % OUTPUT_SIZE_Y)",
                              "((in_data_set_idx + iteration_in_data_set_offset) % OUTPUT_SIZE_X)" };
            } else if (params.mvnMode == MVNMode::ACROSS_CHANNELS) {
                idx_order = { "data_set_idx",
                              "((in_data_set_idx + iteration_in_data_set_offset) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y * OUTPUT_SIZE_Z))",
                              "((in_data_set_idx + iteration_in_data_set_offset) / (OUTPUT_SIZE_X * OUTPUT_SIZE_Y) % OUTPUT_SIZE_Z)",
                              "((in_data_set_idx + iteration_in_data_set_offset) / OUTPUT_SIZE_X % OUTPUT_SIZE_Y)",
                              "((in_data_set_idx + iteration_in_data_set_offset) % OUTPUT_SIZE_X)" };
            }
        }

        auto boundary_check = BoundaryCheck::DISABLED;
        if (params.has_dynamic_tensors()) {
            boundary_check = BoundaryCheck::ENABLED;
        } else {
            for (const auto& fused_op : params.fused_ops) {
                OPENVINO_ASSERT(fused_op.output_tensors.size() == 1, "Design changed to allow multiple layouts, this path is not expected to be impacted.");
                if (!fused_op.output_tensors[0].SameDims(params.outputs[0])) {
                    boundary_check = BoundaryCheck::ENABLED;
                    break;
                }
            }
        }
        auto conf = FusedOpsConfiguration("", idx_order, "result", activation_dt, 1, LoadType::LT_UNALIGNED, boundary_check);
        jit.Merge(MakeFusedOpsJitConstants(params, { conf }));
    }

    return jit;
}

KernelsData MVNKernelBfyxOpt::GetKernelsData(const Params& params) const {
    auto kds = GetCommonKernelsData(params);
    if (!kds.empty()) {
        const auto& mvn_p = static_cast<const mvn_params&>(params);
        const auto cfg = GetScalarRegCacheConfig(mvn_p);
        if (cfg.enabled && !kds[0].kernels.empty()) {
            ScalarDescriptor s;
            s.t = ScalarDescriptor::Types::UINT32;
            s.v.u32 = static_cast<uint32_t>(cfg.lws0);
            kds[0].kernels[0].params.scalars.push_back(s);
        }
        GetUpdateDispatchDataFunc(kds[0]);
    }
    return kds;
}

KernelsPriority MVNKernelBfyxOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_7;
}
}  // namespace kernel_selector
