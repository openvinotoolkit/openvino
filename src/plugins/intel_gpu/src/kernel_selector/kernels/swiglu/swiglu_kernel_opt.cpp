// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "swiglu_kernel_opt.h"
#include "dynamic_quantize/dynamic_quantize_kernel_params.h"
#include "kernel_selector_utils.h"
#include <algorithm>
#include <string>
#include <vector>

namespace {
constexpr size_t kSubgroupSize = 16;
constexpr size_t kMaxItemsPerWi = 64;

std::vector<kernel_selector::fused_operation_desc>::const_iterator get_dq_it(const kernel_selector::swiglu_params& params) {
    return std::find_if(params.fused_ops.begin(), params.fused_ops.end(), [](const kernel_selector::fused_operation_desc& f) {
        return f.GetType() == kernel_selector::KernelType::DYNAMIC_QUANTIZE;
    });
}

bool has_dynamic_quantize_post_op(const kernel_selector::swiglu_params& params) {
    return get_dq_it(params) != params.fused_ops.end();
}

bool has_i8_dq_post_op(const kernel_selector::swiglu_params& params) {
    const auto it = get_dq_it(params);
    if (it == params.fused_ops.end()) {
        return false;
    }
    const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*it->op_params).attrs;
    return dq_attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
           dq_attrs.quantization_dt == ov::element::i8 &&
           dq_attrs.scale_dt == ov::element::f16;
}

size_t get_i8_dq_group_size(const kernel_selector::swiglu_params& params) {
    const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*get_dq_it(params)->op_params).attrs;
    return dq_attrs.group_sizes.empty() ? 0U : static_cast<size_t>(dq_attrs.group_sizes.back());
}

// Returns dims in outer-to-inner memory order for bfyx/bfzyx.
std::vector<kernel_selector::Tensor::Dim> get_ordered_dims(const kernel_selector::DataTensor& t) {
    if (t.GetLayout() == kernel_selector::DataLayout::bfzyx) {
        return {t.Batch(), t.Feature(), t.Z(), t.Y(), t.X()};
    }
    return {t.Batch(), t.Feature(), t.Y(), t.X()};
}

// Returns true if elements along `axis` are contiguous in memory (unit stride) and all trailing dims are 1 without padding.
bool is_innermost_contiguous_axis(const kernel_selector::DataTensor& t, int32_t axis) {
    if (t.GetLayout() != kernel_selector::DataLayout::bfyx &&
        t.GetLayout() != kernel_selector::DataLayout::bfzyx) {
        return false;
    }
    const auto dims = get_ordered_dims(t);
    if (axis < 0 || static_cast<size_t>(axis) >= dims.size()) {
        return false;
    }
    for (const auto& d : dims) {
        if (d.pad.is_dynamic) {
            return false;
        }
    }
    for (size_t i = static_cast<size_t>(axis) + 1; i < dims.size(); ++i) {
        if (dims[i].v != 1 || dims[i].pad.before != 0 || dims[i].pad.after != 0) {
            return false;
        }
    }
    return dims[static_cast<size_t>(axis)].pitch == 1;
}

size_t get_innermost_glu_row_size(const kernel_selector::swiglu_params& params) {
    const auto& output = params.outputs[0];
    if (!is_innermost_contiguous_axis(output, params.axis)) {
        return 0;
    }
    const auto dims = get_ordered_dims(output);
    return dims[static_cast<size_t>(params.axis)].v;
}

size_t get_dq_block_size(size_t items_per_wi) {
    for (size_t bs : {8UL, 4UL, 2UL}) {
        if (items_per_wi % bs == 0) {
            return bs;
        }
    }
    return 1;
}
}  // namespace

namespace kernel_selector {
ParamsKey SwiGLUKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

KernelsPriority SwiGLUKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_1;
}

DeviceFeaturesKey SwiGLUKernelOpt::get_required_device_features_key(const Params& params) const {
    DeviceFeaturesKey k;
    if (has_dynamic_quantize_post_op(static_cast<const swiglu_params&>(params))) {
        k.requires_subgroups();
        k.requires_subgroup_reduce();
        k.requires_reqd_subgroup_size();
    }
    return k;
}

bool SwiGLUKernelOpt::Validate(const Params& p) const {
    if (!SwiGLUKernelBase::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& params = static_cast<const swiglu_params&>(p);
    const bool has_dq = has_dynamic_quantize_post_op(params);
    if (params.outputs[0].GetDType() == Datatype::INT8 && !has_dq) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (!has_dq) {
        // The unfused path indexes flat linear offsets and does not support padded tensors.
        if (params.inputs[0].PitchesDifferFromLogicalDims() || params.inputs[0].GetFirstElementOffset() != 0 ||
            params.outputs[0].PitchesDifferFromLogicalDims() || params.outputs[0].GetFirstElementOffset() != 0) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        return true;
    }

    if (!has_i8_dq_post_op(params) || params.has_dynamic_tensors() || params.is_shape_agnostic || params.fused_ops.size() != 1U) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (!params.engineInfo.supports_fp16 || params.engineInfo.maxWorkGroupSize < kSubgroupSize) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (params.inputs[0].GetLayout() != params.outputs[0].GetLayout()) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const auto& dq = *get_dq_it(params);
    const auto& dq_attrs = dynamic_cast<const dynamic_quantize_fuse_params&>(*dq.op_params).attrs;
    if (dq_attrs.group_sizes.empty() ||
        !std::all_of(dq_attrs.group_sizes.begin(), dq_attrs.group_sizes.end() - 1, [](uint64_t g) { return g == 1U; }) ||
        dq_attrs.output_storage_type != ov::op::internal::DynamicQuantize::OutputStorageType::Planar ||
        (dq_attrs.precomputed_reduction && dq_attrs.precomputed_reduction_dt != ov::element::i32)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    for (size_t i = 0U; i < dq_attrs.scales_zp_output_order.size(); ++i) {
        if (dq_attrs.scales_zp_output_order[i] != i) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    const size_t expected_outputs = dq_attrs.precomputed_reduction ? 3U : 2U;
    if (dq.output_tensors.size() != expected_outputs) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    for (size_t oi = 1U; oi < dq.output_tensors.size(); ++oi) {
        const auto& out_tensor = dq.output_tensors[oi];
        const auto& dims = out_tensor.GetDims();
        const bool no_dynamic_pad = std::all_of(dims.begin(), dims.end(), [](const auto& d) {
            return !d.pad.is_dynamic;
        });
        const Datatype expected_dt = (oi == 1U) ? Datatype::F16 : Datatype::INT32;
        if (out_tensor.GetLayout() != params.outputs[0].GetLayout() || !no_dynamic_pad || out_tensor.GetDType() != expected_dt) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }

    const size_t row_size = get_innermost_glu_row_size(params);
    const size_t group_size = get_i8_dq_group_size(params);
    const bool supported = row_size > 0U &&
                           (params.outputs[0].LogicalSize() / row_size) > 0U &&
                           is_innermost_contiguous_axis(params.inputs[0], params.axis) &&
                           group_size >= 32U &&
                           group_size % kSubgroupSize == 0U &&
                           group_size / kSubgroupSize <= kMaxItemsPerWi &&
                           group_size <= row_size &&
                           row_size % group_size == 0U &&
                           (static_cast<size_t>(params.glu_stride) == row_size || params.glu_stride == 2);
    if (!supported) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    return true;
}

CommonDispatchData SwiGLUKernelOpt::SetDefault(const swiglu_params& params) const {
    if (!has_i8_dq_post_op(params)) {
        return SwiGLUKernelBase::SetDefault(params);
    }

    CommonDispatchData dispatchData;
    const size_t row_size = get_innermost_glu_row_size(params);
    const size_t group_size = get_i8_dq_group_size(params);
    const size_t groups_per_row = row_size / group_size;
    const size_t num_rows = params.outputs[0].LogicalSize() / row_size;
    const size_t gws0 = groups_per_row * kSubgroupSize;

    const size_t max_wg = std::min<size_t>(256, params.engineInfo.maxWorkGroupSize);
    const size_t max_sg = std::max<size_t>(1, max_wg / kSubgroupSize);
    size_t sg_per_wg = 1;
    for (size_t s = std::min(groups_per_row, max_sg); s >= 1; --s) {
        if (groups_per_row % s == 0) {
            sg_per_wg = s;
            break;
        }
    }
    const size_t lws0 = sg_per_wg * kSubgroupSize;
    size_t lws1 = 1;
    const size_t max_lws1 = max_wg / lws0;
    for (size_t r = std::min(num_rows, max_lws1); r >= 1; --r) {
        if (num_rows % r == 0) {
            lws1 = r;
            break;
        }
    }

    dispatchData.gws = {gws0, num_rows, 1};
    dispatchData.lws = {lws0, lws1, 1};
    return dispatchData;
}

JitConstants SwiGLUKernelOpt::GetJitConstants(const swiglu_params& params, const CommonDispatchData& dispatchData) const {
    auto jit = SwiGLUKernelBase::GetJitConstants(params, dispatchData);

    if (has_i8_dq_post_op(params)) {
        const size_t row_size = get_innermost_glu_row_size(params);
        const size_t group_size = get_i8_dq_group_size(params);
        const size_t items_per_wi = group_size / kSubgroupSize;
        const auto& dq = *get_dq_it(params);
        const auto& dq_attrs = dynamic_cast<const dynamic_quantize_fuse_params&>(*dq.op_params).attrs;

        jit.AddConstants({
            MakeJitConstant("HAS_DYNAMIC_QUANTIZE", "1"),
            MakeJitConstant("SUB_GROUP_SIZE", kSubgroupSize),
            MakeJitConstant("DQ_I8_GROUP_SIZE", group_size),
            MakeJitConstant("DQ_ITEMS_PER_WI", items_per_wi),
            MakeJitConstant("DQ_BLOCK_SIZE", get_dq_block_size(items_per_wi)),
            MakeJitConstant("DQ_ROW_SIZE", row_size),
            MakeJitConstant("OUTPUT1", dq.output_tensors[1]),
        });
        if (params.inputs[0].GetDType() == Datatype::BF16) {
            jit.AddConstant(MakeJitConstant("DQ_ROUND_TO_BF16", "1"));
        }
        if (dq_attrs.precomputed_reduction) {
            OPENVINO_ASSERT(dq.output_tensors.size() == 3,
                            "Fused dynamic quantize with precomputed reduction is expected to have 3 outputs");
            jit.AddConstants({
                MakeJitConstant("GENERATE_PRECOMPUTED_REDUCTION", "1"),
                MakeJitConstant("OUTPUT2", dq.output_tensors[2]),
            });
        }
    }
    return jit;
}
}  // namespace kernel_selector
