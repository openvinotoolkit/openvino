// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mvn_kernel_bzyxf.hpp"

#include <algorithm>
#include <limits>

#include "common_tools.h"
#include "kernel_selector_utils.h"

namespace kernel_selector {

namespace {
constexpr size_t simd = 16;
constexpr size_t max_features = 32;
constexpr size_t items_per_wi = 16;
constexpr size_t max_groups = 512;

size_t stats_lws(const EngineInfo& info) {
    return std::max<size_t>(std::min<size_t>(info.maxWorkGroupSize, 256) / simd, 1) * simd;
}
}  // namespace

ParamsKey MVNKernel_bzyxf::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableInputLayout(DataLayout::bzyxf);
    k.EnableOutputLayout(DataLayout::bzyxf);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableDifferentTypes();
    k.EnableBatching();
    k.EnableMVNMode(MVNMode::WITHIN_CHANNELS);
    k.EnableMVNNormalizeVariance();
    return k;
}

DeviceFeaturesKey MVNKernel_bzyxf::get_required_device_features_key(const Params& params) const {
    auto k = get_common_subgroups_device_features_key(params);
    k.requires_subgroup_shuffle();
    return k;
}

bool MVNKernel_bzyxf::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const auto& params = static_cast<const mvn_params&>(p);
    if (params.has_dynamic_tensors()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    if (in.Feature().v > max_features || in.LogicalSize() == 0) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // The stats kernel writes each feature's group partial from the work-item with that local id.
    if (stats_lws(params.engineInfo) < in.Feature().v) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // The spatial size is a 32-bit JIT constant and the spatial loop counters are uint.
    if (in.X().v * in.Y().v * in.Z().v > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    // Kernel addresses data as a dense [b][zyx][f] array.
    if (in.PitchesDifferFromLogicalDims() || out.PitchesDifferFromLogicalDims()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    return true;
}

MVNKernel_bzyxf::StageDispatch MVNKernel_bzyxf::SetStageDispatch(const mvn_params& params) const {
    const auto& out = params.outputs[0];
    const size_t batch = out.Batch().v;
    const size_t features = out.Feature().v;
    const size_t spatial = out.X().v * out.Y().v * out.Z().v;

    const size_t lws = stats_lws(params.engineInfo);

    StageDispatch d;
    d.groups = std::max<size_t>(1, std::min(max_groups, CeilDiv(spatial, lws * items_per_wi)));

    d.stats.gws = {lws * d.groups, batch, 1};
    d.stats.lws = {lws, 1, 1};

    d.finalize.gws = {features, batch, 1};
    d.finalize.lws = {1, 1, 1};

    d.normalize.gws = {spatial, batch, 1};
    d.normalize.lws = GetOptimalLocalWorkGroupSizes(d.normalize.gws, params.engineInfo);
    return d;
}

void MVNKernel_bzyxf::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const mvn_params&>(params);
        auto d = SetStageDispatch(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 3, "[GPU] Invalid kernels size for update dispatch data func");
        const DispatchData* stages[] = {&d.stats, &d.finalize, &d.normalize};
        for (size_t i = 0; i < 3; ++i) {
            kd.kernels[i].params.workGroups.global = stages[i]->gws;
            kd.kernels[i].params.workGroups.local = stages[i]->lws;
            kd.kernels[i].skip_execution = KernelData::SkipKernelExecution(prim_params);
        }
    };
}

KernelsData MVNKernel_bzyxf::GetKernelsData(const Params& p) const {
    if (!Validate(p)) {
        return {};
    }
    const auto& params = static_cast<const mvn_params&>(p);
    const auto d = SetStageDispatch(params);
    const size_t batch = params.outputs[0].Batch().v;
    const size_t features = params.outputs[0].Feature().v;

    KernelData kd = KernelData::Default<mvn_params>(params, 3);
    const auto kernel_name = GetKernelName(params);

    auto base_jit = [&](const DispatchData& dd) {
        auto jit = Parent::GetJitConstants(params, dd);
        jit.Merge(MakeTypeJitConstants(GetActivationType(params), "ACTIVATION"));
        jit.AddConstant(MakeJitConstant("SIMD", simd));
        jit.AddConstant(MakeJitConstant("GROUPS", d.groups));
        return jit;
    };

    {
        auto jit = base_jit(d.stats);
        jit.AddConstant(MakeJitConstant("MVN_KERNEL_STATS", 1));
        jit.AddConstant(MakeJitConstant("LWS", d.stats.lws[0]));
        jit.AddConstant(MakeJitConstant("GWS", d.stats.gws[0]));
        auto entry_point = GetEntryPoint(kernel_name, params.layerID, params, 0);
        auto& kernel = kd.kernels[0];
        FillCLKernelData(kernel, d.stats, params.engineInfo, kernel_name, CreateJit(kernel_name, jit, entry_point),
                         entry_point, "", false, false, 0, 0);
        kernel.params.arguments.clear();
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INPUT, 0});
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        kd.internalBuffers.push_back(batch * d.groups * features * 5 * sizeof(float));
    }
    {
        auto jit = base_jit(d.finalize);
        jit.AddConstant(MakeJitConstant("MVN_KERNEL_FINALIZE", 1));
        auto entry_point = GetEntryPoint(kernel_name, params.layerID, params, 1);
        auto& kernel = kd.kernels[1];
        FillCLKernelData(kernel, d.finalize, params.engineInfo, kernel_name, CreateJit(kernel_name, jit, entry_point),
                         entry_point, "", false, false, 0, 0);
        kernel.params.arguments.clear();
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INPUT, 0});
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 0});
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
        kd.internalBuffers.push_back(batch * features * 3 * sizeof(float));
    }
    {
        auto jit = base_jit(d.normalize);
        jit.AddConstant(MakeJitConstant("MVN_KERNEL_NORMALIZE", 1));
        if (!params.fused_ops.empty()) {
            std::vector<std::string> idx_order = {"b", "f", "z", "y", "x"};
            auto conf = FusedOpsConfiguration("", idx_order, "result", GetActivationType(params));
            jit.Merge(MakeFusedOpsJitConstants(params, {conf}));
        }
        auto entry_point = GetEntryPoint(kernel_name, params.layerID, params, 2);
        auto& kernel = kd.kernels[2];
        FillCLKernelData(kernel, d.normalize, params.engineInfo, kernel_name, CreateJit(kernel_name, jit, entry_point),
                         entry_point, "", false, false, 1, GetFusedPrimitiveInputsCount(params));
        kernel.params.arguments.push_back({ArgumentDescriptor::Types::INTERNAL_BUFFER, 1});
    }
    kd.internalBufferDataType = Datatype::F32;
    GetUpdateDispatchDataFunc(kd);
    return {kd};
}

KernelsPriority MVNKernel_bzyxf::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_4;
}

}  // namespace kernel_selector
