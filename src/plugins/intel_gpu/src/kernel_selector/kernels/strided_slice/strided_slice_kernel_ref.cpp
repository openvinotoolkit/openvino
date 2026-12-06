// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "strided_slice_kernel_ref.h"

#include <algorithm>
#include <string>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

template <typename T>
static void makeJitConstForParam(JitConstants& jit, const std::string name, const T& vec) {
    jit.AddConstant(MakeJitConstant(name + "_SIZES", vec));
    jit.AddConstant(MakeJitConstant(name + "_BATCH", vec[0]));
    jit.AddConstant(MakeJitConstant(name + "_FEATURE", vec[1]));
    if (vec.size() == 6) {  // BFWZYX
        jit.AddConstant(MakeJitConstant(name + "_W", vec[2]));
        jit.AddConstant(MakeJitConstant(name + "_Z", vec[3]));
        jit.AddConstant(MakeJitConstant(name + "_Y", vec[4]));
        jit.AddConstant(MakeJitConstant(name + "_X", vec[5]));
    } else if (vec.size() == 5) {  // BFZYX
        jit.AddConstant(MakeJitConstant(name + "_W", 0));
        jit.AddConstant(MakeJitConstant(name + "_Z", vec[2]));
        jit.AddConstant(MakeJitConstant(name + "_Y", vec[3]));
        jit.AddConstant(MakeJitConstant(name + "_X", vec[4]));
    } else {  // BFYX
        jit.AddConstant(MakeJitConstant(name + "_W", 0));
        jit.AddConstant(MakeJitConstant(name + "_Z", 0));
        jit.AddConstant(MakeJitConstant(name + "_Y", vec[2]));
        jit.AddConstant(MakeJitConstant(name + "_X", vec[3]));
    }
}

static size_t GetUsedOutDimsCount(const strided_slice_params& params) {
    auto dims = params.outputs[0].GetDims();
    size_t first_non_unit_dim = 0;  // order is xy(zw)fb, so by default consider that we use all dims
    for (size_t i = 0; i < dims.size(); i++) {
        if (dims[i].v != 1) {
            break;
        }
        first_non_unit_dim = i;
    }
    return dims.size() - first_non_unit_dim;
}

ParamsKey StridedSliceKernelRef::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::INT64);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::INT64);
    k.EnableAllInputLayout();
    k.EnableAllOutputLayout();
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

bool StridedSliceKernelRef::Validate(const Params& p) const {
    if (p.GetType() != KernelType::STRIDED_SLICE) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const strided_slice_params& params = static_cast<const strided_slice_params&>(p);
    if (params.inputs.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (params.outputs[0].Dimentions() > 6 || params.inputs[0].Dimentions() > 6) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    for (const auto& fused_op : params.fused_ops) {
        if (!IsFusedPrimitiveSupported(fused_op)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    bool shrink_mode = std::find(params.shrink_axis_mask.begin(), params.shrink_axis_mask.end(), 1) != params.shrink_axis_mask.end();
    if (shrink_mode) {
        size_t shrinked_axes = std::count_if(params.shrink_axis_mask.begin(), params.shrink_axis_mask.end(), [](const uint8_t& v) {
            return v == 1;
        });
        size_t used_out_dims = GetUsedOutDimsCount(params);

        // Count of actual output dims + count of shrinked axes shouldn't exceed 5 to be able to find input index correctly
        if (used_out_dims + shrinked_axes > 6) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }
    return true;
}

CommonDispatchData StridedSliceKernelRef::SetDefault(const strided_slice_params& params) const {
    CommonDispatchData dispatchData;
    auto in_layout = params.inputs[0].GetLayout();
    auto out_layout = params.outputs[0].GetLayout();
    std::vector<std::vector<Tensor::DataChannelName>> dims_by_gws = {
        {Tensor::DataChannelName::BATCH},
        {Tensor::DataChannelName::FEATURE},
        {Tensor::DataChannelName::X, Tensor::DataChannelName::Y, Tensor::DataChannelName::Z, Tensor::DataChannelName::W}};

    // If the new_axis_mask is set, then begin, end, and stride are ignored
    // and a new length 1 dimension is adding. Input data just copying to output
    // TODO: remove data copying in case where only shape size changing
    dispatchData.gws = {params.outputs[0].Batch().v,
                        params.outputs[0].Feature().v,
                        params.outputs[0].W().v * params.outputs[0].Z().v * params.outputs[0].Y().v * params.outputs[0].X().v};

    dispatchData.lws = GetOptimalLocalWorkGroupSizes(dispatchData.gws, params.engineInfo, in_layout, out_layout, dims_by_gws);

    return dispatchData;
}

inline std::string GetInputTypeStr(uint32_t idx) {
    return "INPUT" + std::to_string(idx) + "_TYPE";
}

inline std::string GetToInputTypeStr(uint32_t idx) {
    return "TO_" + GetInputTypeStr(idx);
}

inline std::string GetInputIndexStr(uint32_t idx) {
    return "INPUT" + std::to_string(idx) + "_GET_INDEX";
}

JitConstants StridedSliceKernelRef::GetJitConstants(const strided_slice_params& params) const {
    JitConstants jit = MakeBaseParamsJitConstants(params);

    if (params.begin_type == base_params::ArgType::Input || params.has_dynamic_tensors()) {
        jit.AddConstant(MakeJitConstant("BEGIN_TYPE", GetInputTypeStr(params.GetIndexBegin())));
        jit.AddConstant(MakeJitConstant("TO_BEGIN_TYPE", GetToInputTypeStr(params.GetIndexBegin())));
        jit.AddConstant(MakeJitConstant("BEGIN_GET_INDEX", GetInputIndexStr(params.GetIndexBegin())));
        jit.AddConstant(MakeJitConstant("BEGIN_DIMS", params.begin_dims));
        makeJitConstForParam(jit, "BEGIN", params.begin_mask);
    } else {
        makeJitConstForParam(jit, "SLICE_BEGIN", params.striding_params[0]);
    }
    if (params.end_type == base_params::ArgType::Input || params.has_dynamic_tensors()) {
        jit.AddConstant(MakeJitConstant("END_TYPE", GetInputTypeStr(params.GetIndexEnd())));
        jit.AddConstant(MakeJitConstant("TO_END_TYPE", GetToInputTypeStr(params.GetIndexEnd())));
        jit.AddConstant(MakeJitConstant("END_GET_INDEX", GetInputIndexStr(params.GetIndexEnd())));
        jit.AddConstant(MakeJitConstant("END_DIMS", params.end_dims));
        makeJitConstForParam(jit, "END", params.end_mask);
    } else {
        makeJitConstForParam(jit, "SLICE_END", params.striding_params[1]);
    }
    if (params.stride_type == base_params::ArgType::Input || params.has_dynamic_tensors()) {
        jit.AddConstant(MakeJitConstant("STRIDE_TYPE", GetInputTypeStr(params.GetIndexStride())));
        jit.AddConstant(MakeJitConstant("STRIDE_GET_INDEX", GetInputIndexStr(params.GetIndexStride())));
        jit.AddConstant(MakeJitConstant("STRIDE_DIMS", params.stride_dims));
    } else {
        makeJitConstForParam(jit, "SLICE_STEPS", params.striding_params[2]);
    }
    jit.AddConstant(MakeJitConstant("NEW_AXIS_MODE", std::find(params.new_axis_mask.begin(), params.new_axis_mask.end(), 1) != params.new_axis_mask.end()));

    std::vector<int> dims_indexes;
    bool ellipsis_mode = std::find(params.ellipsis_mask.begin(), params.ellipsis_mask.end(), 1) != params.ellipsis_mask.end();
    if (ellipsis_mode) {
        size_t ellipsis_pos1 = 0;
        for (size_t i = 0; i < params.ellipsis_mask.size(); i++) {
            if (params.ellipsis_mask[i] == 1) {
                ellipsis_pos1 = i;
                break;
            }
        }

        const size_t output_rank = params.outputs[0].Dimentions();
        const size_t skip_dims_num = output_rank - params.ellipsis_mask.size() + 1;
        int dim_counter = 0;

        for (size_t i = 0; i < ellipsis_pos1; i++) {
            dims_indexes.push_back(dim_counter++);
        }

        for (size_t i = 0; i < skip_dims_num; i++) {
            dims_indexes.push_back(-1);
        }

        dim_counter++;
        for (size_t i = 0; i < params.ellipsis_mask.size() - ellipsis_pos1 - 1; i++) {
            dims_indexes.push_back(dim_counter++);
        }

        OPENVINO_ASSERT(dims_indexes.size() == output_rank, "[GPU] Number of indexes is expected to match with output rank");
    } else {
        dims_indexes.resize(params.outputs[0].Dimentions());
        std::iota(dims_indexes.begin(), dims_indexes.end(), 0);
    }
    makeJitConstForParam(jit, "DIM_IDX", dims_indexes);

    bool shrink_mode = std::find(params.shrink_axis_mask.begin(), params.shrink_axis_mask.end(), 1) != params.shrink_axis_mask.end();
    if (shrink_mode) {
        jit.AddConstant(MakeJitConstant("SHRINK_MODE", true));
        makeJitConstForParam(jit, "SHRINK", params.shrink_axis_mask);
        std::vector<std::string> bfwzyx_in_order;
        if (params.outputs[0].Dimentions() == 6) {
            bfwzyx_in_order = {"batch", "feature", "w", "z", "y", "x"};
        } else if (params.outputs[0].Dimentions() == 5) {
            bfwzyx_in_order = {"batch", "feature", "z", "y", "x"};
        } else {
            bfwzyx_in_order = {"batch", "feature", "y", "x"};
        }

        // Insert zeroes to indices order for shinked axes
        for (size_t i = 0; i < params.shrink_axis_mask.size(); i++) {
            if (params.shrink_axis_mask[i] == 1) {
                bfwzyx_in_order.insert(bfwzyx_in_order.begin() + i, "0");
            }
        }

        auto get_input_idx_order = [&](std::vector<std::string> bfwzyx_in_order) -> std::string {
            std::string order = bfwzyx_in_order[0] + "," + bfwzyx_in_order[1] + "," + bfwzyx_in_order[2] + "," + bfwzyx_in_order[3] + "," + bfwzyx_in_order[4];
            if (bfwzyx_in_order.size() == 6) {
                order += "," + bfwzyx_in_order[5];
            }
            return order;
        };
        // Erase indices that exceeds 6d tensor. It should be safe, because we check in Validate method that
        // shrinked axes don't result in too big dims count
        while (bfwzyx_in_order.size() > 6) {
            bfwzyx_in_order.pop_back();
        }

        jit.AddConstant(MakeJitConstant("INPUT_INDICES_ORDER", get_input_idx_order(bfwzyx_in_order)));
    }

    return jit;
}

void StridedSliceKernelRef::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [this](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const strided_slice_params&>(params);
        auto dispatchData = SetDefault(prim_params);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

KernelsData StridedSliceKernelRef::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<strided_slice_params>(params);
    strided_slice_params& newParams = *static_cast<strided_slice_params*>(kd.params.get());

    assert(params.GetType() == KernelType::STRIDED_SLICE);

    auto dispatchData = SetDefault(newParams);
    auto entry_point = GetEntryPoint(kernelName, newParams.layerID, params);
    auto cldnn_jit = GetJitConstants(newParams);
    auto input = newParams.inputs[0];
    auto input_dt = input.GetDType();

    if (!newParams.fused_ops.empty()) {
        std::vector<std::string> idx_order;
        if (input.Dimentions() == 6) {
            idx_order = {"b", "f", "w", "z", "y", "x"};
        } else if (input.Dimentions() == 5) {
            idx_order = {"b", "f", "z", "y", "x"};
        } else if (input.Dimentions() == 4) {
            idx_order = {"b", "f", "y", "x"};
        }
        FusedOpsConfiguration conf = {"", idx_order, "input_data", input_dt, 1};
        cldnn_jit.Merge(MakeFusedOpsJitConstants(newParams, {conf}));
    }
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    auto& kernel = kd.kernels[0];

    GetUpdateDispatchDataFunc(kd);

    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     "",
                     false,
                     false,
                     static_cast<int>(newParams.inputs.size()),
                     0,
                     1,
                     newParams.is_shape_agnostic);

    return {kd};
}

KernelsPriority StridedSliceKernelRef::GetKernelsPriority(const Params& /*params*/) const {
    return DONT_USE_IF_HAVE_SOMETHING_ELSE;
}

namespace {
struct StridedSliceVecConfig {
    size_t vec_size = 1;
    bool vec_axis_x = true;
};

size_t PickStridedSliceVecSize(size_t dim, size_t max_elem_bytes) {
    const size_t max_vec = (max_elem_bytes <= 2) ? 8 : ((max_elem_bytes <= 4) ? 4 : 2);
    const size_t min_vec = (max_elem_bytes >= 8) ? 2 : 4;
    for (size_t v = max_vec; v >= min_vec; v /= 2) {
        if (dim >= v && (dim % v == 0)) {
            return v;
        }
    }
    return 1;
}

StridedSliceVecConfig GetStridedSliceVecConfig(const strided_slice_params& params) {
    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    const size_t max_elem_bytes = std::max<size_t>(in.ElementSize(), out.ElementSize());

    if (!out.X().is_dynamic && out.X().v >= 2) {
        const size_t v = PickStridedSliceVecSize(out.X().v, max_elem_bytes);
        if (v >= 2) {
            return {v, true};
        }
    }
    if (!in.X().is_dynamic && in.X().v == 1 &&
        !out.X().is_dynamic && out.X().v == 1 &&
        !out.Y().is_dynamic && out.Y().v >= 2) {
        const size_t v = PickStridedSliceVecSize(out.Y().v, max_elem_bytes);
        if (v >= 2) {
            return {v, false};
        }
    }
    return {1, true};
}

void NormalizeStaticSliceAxis(int32_t& step, int32_t& begin_num, int32_t& end_num, size_t dim_size) {
    const int32_t out_num = static_cast<int32_t>(dim_size);
    int32_t real_begin = begin_num < 0 ? begin_num + out_num : begin_num;
    int32_t real_end = end_num < 0 ? end_num + out_num : end_num;
    if (step < 0) {
        real_begin = std::max<int32_t>(0, std::min<int32_t>(out_num - 1, real_begin));
        real_end = std::max<int32_t>(-1, std::min<int32_t>(out_num, real_end));
        if (real_begin < real_end) {
            const int32_t real_stride = -step;
            real_end -= std::max<int32_t>(0, real_end - 1 - real_begin) % real_stride;
            int32_t tmp = real_begin;
            real_begin = --real_end;
            real_end = --tmp;
        }
    } else {
        real_begin = std::max<int32_t>(0, std::min<int32_t>(out_num, real_begin));
        real_end = std::max<int32_t>(0, std::min<int32_t>(out_num, real_end));
        if (real_begin > real_end) {
            const int32_t real_stride = std::max<int32_t>(1, step);
            real_end += std::max<int32_t>(0, real_begin - real_end - 1) % real_stride;
            int32_t tmp = real_begin;
            real_begin = ++real_end;
            real_end = ++tmp;
            step = -real_stride;
        }
    }
    begin_num = real_begin;
    end_num = real_end;
}
}  // namespace

ParamsKey StridedSliceKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableInputDataType(Datatype::UINT8);
    k.EnableInputDataType(Datatype::INT8);
    k.EnableInputDataType(Datatype::INT32);
    k.EnableInputDataType(Datatype::INT64);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::UINT8);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::INT32);
    k.EnableOutputDataType(Datatype::INT64);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableInputLayout(DataLayout::bfwzyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfwzyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

bool StridedSliceKernelOpt::Validate(const Params& p) const {
    if (!StridedSliceKernelRef::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& params = static_cast<const strided_slice_params&>(p);
    if (!params.fused_ops.empty()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& in = params.inputs[0];
    const auto& out = params.outputs[0];
    const auto layout = out.GetLayout();
    if (in.GetLayout() != layout || in.Dimentions() != out.Dimentions()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (layout != DataLayout::bfyx && layout != DataLayout::bfzyx && layout != DataLayout::bfwzyx) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    auto is_all_zero = [](const std::vector<uint8_t>& mask) {
        return std::all_of(mask.begin(), mask.end(), [](uint8_t v) { return v == 0; });
    };
    if (!is_all_zero(params.new_axis_mask) || !is_all_zero(params.shrink_axis_mask) || !is_all_zero(params.ellipsis_mask)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto cfg = GetStridedSliceVecConfig(params);
    if (cfg.vec_size < 2) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    if (cfg.vec_axis_x) {
        if ((!in.is_dynamic() && in.X().pitch != 1) || (!out.is_dynamic() && out.X().pitch != 1)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (params.striding_params.size() == 3 && !params.striding_params[2].empty() && params.striding_params[2].back() != 1) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    } else {
        // Vectorizing along Y requires unit X without static or dynamic X padding so Y_PITCH == 1.
        const bool in_x_unpadded = !in.X().pad.is_dynamic && in.X().pad.before == 0 && in.X().pad.after == 0;
        const bool out_x_unpadded = !out.X().pad.is_dynamic && out.X().pad.before == 0 && out.X().pad.after == 0;
        if (!in_x_unpadded || !out_x_unpadded) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if ((!in.is_dynamic() && in.Y().pitch != 1) || (!out.is_dynamic() && out.Y().pitch != 1)) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (params.striding_params.size() == 3 && params.striding_params[2].size() >= 2 &&
            params.striding_params[2][params.striding_params[2].size() - 2] != 1) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    return true;
}

CommonDispatchData StridedSliceKernelOpt::SetDefault(const strided_slice_params& params) const {
    CommonDispatchData dispatchData;
    const auto cfg = GetStridedSliceVecConfig(params);
    OPENVINO_ASSERT(cfg.vec_size >= 2, "[GPU] Invalid vector size in StridedSliceKernelOpt::SetDefault");

    const auto& out = params.outputs[0];
    const size_t vec_blocks = cfg.vec_axis_x ? (out.X().v / cfg.vec_size) : (out.Y().v / cfg.vec_size);
    const size_t other_spatial = cfg.vec_axis_x ? (out.W().v * out.Z().v * out.Y().v) : (out.W().v * out.Z().v);
    const size_t total_vec_blocks = out.Batch().v * out.Feature().v * other_spatial * vec_blocks;

    if (total_vec_blocks == 0) {
        dispatchData.gws = {0, 1, 1};
        dispatchData.lws = {1, 1, 1};
        return dispatchData;
    }

    const size_t max_wgs = std::min<size_t>(params.engineInfo.maxWorkGroupSize, 256);
    size_t lws0 = 16;
    if (total_vec_blocks >= 256 * 128) {
        lws0 = 256;
    } else if (total_vec_blocks >= 64 * 64) {
        lws0 = 128;
    } else if (total_vec_blocks >= 64) {
        lws0 = 64;
    } else if (total_vec_blocks >= 32) {
        lws0 = 32;
    } else {
        lws0 = 16;
    }
    lws0 = std::max<size_t>(1, std::min(lws0, max_wgs));

    dispatchData.gws = {Align(total_vec_blocks, lws0), 1, 1};
    dispatchData.lws = {lws0, 1, 1};
    return dispatchData;
}

JitConstants StridedSliceKernelOpt::GetJitConstants(const strided_slice_params& params) const {
    JitConstants jit = StridedSliceKernelRef::GetJitConstants(params);
    const auto cfg = GetStridedSliceVecConfig(params);
    const bool pure_copy = params.activations.empty() && params.fused_ops.empty() &&
                           (params.inputs[0].GetDType() == params.outputs[0].GetDType());

    jit.AddConstant(MakeJitConstant("STRIDED_SLICE_VEC_OPT", 1));
    jit.AddConstant(MakeJitConstant("VEC_SIZE", cfg.vec_size));
    jit.AddConstant(MakeJitConstant("VEC_AXIS_X", cfg.vec_axis_x ? 1 : 0));
    jit.AddConstant(MakeJitConstant("PURE_VECTOR_COPY", pure_copy ? 1 : 0));

    const bool has_const_slice_params =
        !params.has_dynamic_tensors() &&
        params.begin_type != base_params::ArgType::Input &&
        params.end_type != base_params::ArgType::Input &&
        params.stride_type != base_params::ArgType::Input &&
        params.striding_params.size() == 3 &&
        params.striding_params[0].size() >= 4 &&
        params.striding_params[1].size() == params.striding_params[0].size() &&
        params.striding_params[2].size() == params.striding_params[0].size();

    if (has_const_slice_params) {
        const auto& in = params.inputs[0];
        const auto& b_vec = params.striding_params[0];
        const auto& e_vec = params.striding_params[1];
        const auto& s_vec = params.striding_params[2];

        int32_t begin_b = b_vec[0], end_b = e_vec[0], step_b = s_vec[0];
        int32_t begin_f = b_vec[1], end_f = e_vec[1], step_f = s_vec[1];
        int32_t begin_w = 0, end_w = 1, step_w = 1;
        int32_t begin_z = 0, end_z = 1, step_z = 1;
        int32_t begin_y = 0, end_y = 1, step_y = 1;
        int32_t begin_x = 0, end_x = 1, step_x = 1;

        NormalizeStaticSliceAxis(step_b, begin_b, end_b, in.Batch().v);
        NormalizeStaticSliceAxis(step_f, begin_f, end_f, in.Feature().v);
        if (b_vec.size() == 6) {
            begin_w = b_vec[2]; end_w = e_vec[2]; step_w = s_vec[2];
            begin_z = b_vec[3]; end_z = e_vec[3]; step_z = s_vec[3];
            begin_y = b_vec[4]; end_y = e_vec[4]; step_y = s_vec[4];
            begin_x = b_vec[5]; end_x = e_vec[5]; step_x = s_vec[5];
            NormalizeStaticSliceAxis(step_w, begin_w, end_w, in.W().v);
            NormalizeStaticSliceAxis(step_z, begin_z, end_z, in.Z().v);
            NormalizeStaticSliceAxis(step_y, begin_y, end_y, in.Y().v);
            NormalizeStaticSliceAxis(step_x, begin_x, end_x, in.X().v);
        } else if (b_vec.size() == 5) {
            begin_z = b_vec[2]; end_z = e_vec[2]; step_z = s_vec[2];
            begin_y = b_vec[3]; end_y = e_vec[3]; step_y = s_vec[3];
            begin_x = b_vec[4]; end_x = e_vec[4]; step_x = s_vec[4];
            NormalizeStaticSliceAxis(step_z, begin_z, end_z, in.Z().v);
            NormalizeStaticSliceAxis(step_y, begin_y, end_y, in.Y().v);
            NormalizeStaticSliceAxis(step_x, begin_x, end_x, in.X().v);
        } else {
            begin_y = b_vec[2]; end_y = e_vec[2]; step_y = s_vec[2];
            begin_x = b_vec[3]; end_x = e_vec[3]; step_x = s_vec[3];
            NormalizeStaticSliceAxis(step_y, begin_y, end_y, in.Y().v);
            NormalizeStaticSliceAxis(step_x, begin_x, end_x, in.X().v);
        }

        jit.AddConstant(MakeJitConstant("STATIC_SLICE_PARAMS", 1));
        jit.AddConstant(MakeJitConstant("STATIC_BEGIN_BATCH", begin_b));
        jit.AddConstant(MakeJitConstant("STATIC_BEGIN_FEATURE", begin_f));
        jit.AddConstant(MakeJitConstant("STATIC_BEGIN_W", begin_w));
        jit.AddConstant(MakeJitConstant("STATIC_BEGIN_Z", begin_z));
        jit.AddConstant(MakeJitConstant("STATIC_BEGIN_Y", begin_y));
        jit.AddConstant(MakeJitConstant("STATIC_BEGIN_X", begin_x));
        jit.AddConstant(MakeJitConstant("STATIC_STEP_BATCH", step_b));
        jit.AddConstant(MakeJitConstant("STATIC_STEP_FEATURE", step_f));
        jit.AddConstant(MakeJitConstant("STATIC_STEP_W", step_w));
        jit.AddConstant(MakeJitConstant("STATIC_STEP_Z", step_z));
        jit.AddConstant(MakeJitConstant("STATIC_STEP_Y", step_y));
        jit.AddConstant(MakeJitConstant("STATIC_STEP_X", step_x));
    } else {
        jit.AddConstant(MakeJitConstant("STATIC_SLICE_PARAMS", 0));
    }

    return jit;
}

KernelsData StridedSliceKernelOpt::GetKernelsData(const Params& params) const {
    if (!Validate(params)) {
        return {};
    }

    KernelData kd = KernelData::Default<strided_slice_params>(params);
    strided_slice_params& newParams = *static_cast<strided_slice_params*>(kd.params.get());

    const std::string cl_template_name = "strided_slice_ref";
    auto dispatchData = SetDefault(newParams);
    auto entry_point = GetEntryPoint(kernelName, newParams.layerID, params);
    auto cldnn_jit = GetJitConstants(newParams);
    auto jit = CreateJit(cl_template_name, cldnn_jit, entry_point);

    auto& kernel = kd.kernels[0];
    GetUpdateDispatchDataFunc(kd);

    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     cl_template_name,
                     jit,
                     entry_point,
                     "",
                     false,
                     false,
                     static_cast<int>(newParams.inputs.size()),
                     0,
                     1,
                     newParams.is_shape_agnostic);

    return {kd};
}

KernelsPriority StridedSliceKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}
}  // namespace kernel_selector
