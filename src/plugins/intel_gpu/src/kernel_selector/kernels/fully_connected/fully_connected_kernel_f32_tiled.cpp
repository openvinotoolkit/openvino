// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "fully_connected_kernel_f32_tiled.h"

namespace kernel_selector {
namespace {
constexpr size_t tile_size = 16;
constexpr size_t min_tile_dimension = 64;
constexpr size_t local_mem_size = (tile_size * tile_size + tile_size * (tile_size + 1)) * sizeof(float);
}  // namespace

ParamsKey FullyConnected_f32_tiled::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableInputWeightsType(WeightsType::F32);
    k.EnableInputLayout(DataLayout::bf);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bf);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableBatching();
    k.EnableNonBiasTerm();
    return k;
}

bool FullyConnected_f32_tiled::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& params = static_cast<const fully_connected_params&>(p);
    const auto& input = params.inputs[0];
    const auto& output = params.outputs[0];

    if (params.is_shape_agnostic || params.engineInfo.maxWorkGroupSize < tile_size * tile_size || params.engineInfo.maxLocalMemSize < local_mem_size) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (input.X().v != 1 || input.Y().v != 1 || input.Z().v != 1 || output.X().v != 1 || output.Y().v != 1 || output.Z().v != 1 ||
        input.Batch().v < min_tile_dimension || input.Feature().v < min_tile_dimension || output.Feature().v < min_tile_dimension ||
        params.weights.IFM().v != input.Feature().v || params.weights.OFM().v != output.Feature().v) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    return true;
}

FullyConnectedKernelBase::DispatchData FullyConnected_f32_tiled::SetDefault(const fully_connected_params& params,
                                                                            int /*autoTuneIndex*/,
                                                                            int /*kernel_number*/) const {
    DispatchData dispatchData;
    dispatchData.gws = {Align(params.outputs[0].Feature().v, tile_size), Align(params.outputs[0].Batch().v, tile_size), 1};
    dispatchData.lws = {tile_size, tile_size, 1};
    return dispatchData;
}

KernelsData FullyConnected_f32_tiled::GetKernelsData(const Params& params) const {
    return GetCommonKernelsData(params, DataLayout::bf, WeightsLayout::oi, EXE_MODE_DEFAULT);
}

KernelsPriority FullyConnected_f32_tiled::GetKernelsPriority(const Params& params) const {
    return params.engineInfo.supports_intel_subgroups || (params.engineInfo.enable_sub_groups_emulation && params.engineInfo.supports_khr_subgroups)
               ? FORCE_PRIORITY_8
               : FORCE_PRIORITY_2;
}

}  // namespace kernel_selector
