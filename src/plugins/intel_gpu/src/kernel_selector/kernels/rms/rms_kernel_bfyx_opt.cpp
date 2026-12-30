// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rms_kernel_bfyx_opt.h"
#include "kernel_selector_utils.h"
#include <string>

#include "dynamic_quantize/dynamic_quantize_kernel_params.h"

namespace {
    std::vector<kernel_selector::fused_operation_desc>::const_iterator get_dq_it(const kernel_selector::rms_params& params) {
        return std::find_if(params.fused_ops.begin(), params.fused_ops.end(), [](const kernel_selector::fused_operation_desc& f) {
            return f.GetType() == kernel_selector::KernelType::DYNAMIC_QUANTIZE;
        });
    }

    bool has_dynamic_quantize_post_op(const kernel_selector::rms_params& params) {
        return get_dq_it(params) != params.fused_ops.end();
    }

    // Symmetric int8 DQ: the only non-mxfp8 quantize scheme this kernel supports.
    bool has_i8_dq_post_op(const kernel_selector::rms_params& params) {
        const auto it = get_dq_it(params);
        if (it == params.fused_ops.end()) {
            return false;
        }
        const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*it->op_params).attrs;
        return dq_attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
               dq_attrs.quantization_dt == ov::element::i8;
    }

    size_t get_i8_dq_group_size(const kernel_selector::rms_params& params) {
        const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*get_dq_it(params)->op_params).attrs;
        return dq_attrs.group_sizes.back();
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
} // namespace

namespace kernel_selector {
static constexpr size_t subgroup_size = 16;
// Upper bound of the per-work-item register cache for fused symmetric int8 DQ.
static constexpr size_t max_i8_dq_items_num = 64;

// Local memory holds one accumulator per work item, so it bounds LWS next to the device limit.
static size_t get_max_lws(const rms_params& params) {
    const auto local_mem_per_wi = 2 * BytesPerElement(params.inputs[0].GetDType());
    return std::min(params.engineInfo.maxWorkGroupSize, params.engineInfo.maxLocalMemSize / local_mem_per_wi);
}

static bool is_feature_axis_normalization(const rms_params& params) {
    const auto axis = params.axis < 0 ? params.axis + params.ov_input_rank : params.axis;
    return axis == 1 && (params.ov_input_rank == 4 || params.ov_input_rank == 5);
}

// Compute maximum possible LWS that does not exceed device capabilities and optimizes number of global memory reads
static std::pair<size_t, size_t> get_item_num_and_lws(const rms_params params, size_t data_size) {
    size_t lws = 1;
    size_t itemsNum = data_size;
    const auto max_lws = get_max_lws(params);

    // Fused int8 DQ: one block per sub group, one work group covers the whole row.
    if (has_i8_dq_post_op(params)) {
        const size_t per_wi = get_i8_dq_group_size(params) / subgroup_size;
        // Rows too big for one work group or oversized per-lane caches stay on the trivial dispatch; Validate rejects them.
        if (per_wi != 0 && per_wi <= max_i8_dq_items_num && data_size % per_wi == 0 && data_size / per_wi <= max_lws) {
            return {per_wi, data_size / per_wi};
        }
        return {itemsNum, lws};
    }

    while ((itemsNum > 8 || lws < itemsNum) && (2 * lws <= max_lws)) {
        if (has_dynamic_quantize_post_op(params) && (itemsNum / 2) % 2 == 1) {
            break;
        }
        lws *= 2;
        itemsNum /= 2;
    }
    return {itemsNum, lws};
}

ParamsKey RMSKernelBfyxOpt::GetSupportedKey() const {
    ParamsKey k;
    k.EnableInputDataType(Datatype::F16);
    k.EnableInputDataType(Datatype::BF16);
    k.EnableInputDataType(Datatype::F32);
    k.EnableOutputDataType(Datatype::F16);
    k.EnableOutputDataType(Datatype::BF16);
    k.EnableOutputDataType(Datatype::F32);
    // Published by a fused symmetric int8 dynamic quantize.
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::F8E4M3);
    k.EnableOutputDataType(Datatype::F8E5M2);
    k.EnableOutputDataType(Datatype::F8E8M0);
    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    // The feature-axis path addresses input and output through get_input_index()/get_output_index(), which
    // are layout-aware, so blocked tensors are served by the same code. The other path reads a normalized
    // row as contiguous memory and is therefore restricted to the plain layouts in Validate().
    k.EnableInputLayout(DataLayout::b_fs_yx_fsv16);
    k.EnableInputLayout(DataLayout::b_fs_zyx_fsv16);
    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::b_fs_yx_fsv16);
    k.EnableOutputLayout(DataLayout::b_fs_zyx_fsv16);
    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDifferentTypes();
    k.EnableDynamicShapesSupport();
    return k;
}

DeviceFeaturesKey RMSKernelBfyxOpt::get_required_device_features_key(const Params& params) const {
    DeviceFeaturesKey k;
    k.requires_subgroups();
    k.requires_subgroup_reduce();
    k.requires_reqd_subgroup_size();

    return k;
}

JitConstants RMSKernelBfyxOpt::GetJitConstants(const rms_params& params, DispatchData dispatchData) const {
    auto jit = Parent::GetJitConstants(params, dispatchData);

    bool gamma_is_scalar = false;
    if (params.elementwise_affine && !params.inputs[1].is_dynamic()) {
        gamma_is_scalar = params.inputs[1].LogicalSize() == 1;
    }
    jit.AddConstant(MakeJitConstant("RMS_GAMMA_IS_SCALAR", gamma_is_scalar));

    const bool feature_axis = is_feature_axis_normalization(params);
    jit.AddConstant(MakeJitConstant("RMS_FEATURE_AXIS", feature_axis));
    if (feature_axis) {
        if (!params.fused_ops.empty()) {
            std::vector<std::string> idx_order;
            if (params.inputs[0].GetDims().size() == 5) {
                idx_order = {"(b_idx)", "(f_idx)", "(z_idx)", "(y_idx)", "(x_idx)"};
            } else {
                idx_order = {"(b_idx)", "(f_idx)", "(y_idx)", "(x_idx)"};
            }
            auto conf = FusedOpsConfiguration("", idx_order, "normalized", params.outputs[0].GetDType(), 1);
            jit.Merge(MakeFusedOpsJitConstants(params, {conf}));
        }
    }

    // Check for any padding (dynamic or static) on input dimensions.
    // The flat addressing path (data_idx * data_size) assumes contiguous memory,
    // which breaks when padding introduces gaps between slices (e.g., from in-place crop).
    // Switch to per-dimension indexed addressing via get_input_index() in that case.
    bool has_padding = false;
    for (const auto& dim : params.inputs[0].GetDims()) {
        if (dim.pad.is_dynamic || dim.pad.before != 0 || dim.pad.after != 0) {
            has_padding = true;
            break;
        }
    }

    if (has_padding) {
        jit.AddConstant(MakeJitConstant("HAS_PADDING", 1));
    }

    if (params.has_dynamic_tensors()) {
        const auto& input = params.inputs[0];
        DimensionAccessHelperJit dims(input);
        std::string data_size;
        if (feature_axis) {
            data_size = dims.f();
        } else {
            switch (params.ov_input_rank) {
            case 1:
                data_size = dims.b();
                break;
            case 2:
                data_size = dims.f();
                break;
            case 3:
                data_size = dims.y();
                break;
            default:
                data_size = dims.x();
                break;
            }
        }

        const std::string lws_0 = "get_local_size(0)";
        // data_size string starts digit when it has static dim.
        bool is_static_data_size = std::isdigit(data_size[0]) != 0;
        size_t stack_size = 33;
        if (is_static_data_size) {
            auto item_num_and_lws = get_item_num_and_lws(params, stoi(data_size));
            stack_size = cldnn::ceil_div(std::stoi(data_size), item_num_and_lws.second);
        }
        jit.AddConstants({
            MakeJitConstant("DATA_SIZE", data_size),
            MakeJitConstant("LWS", lws_0),
            MakeJitConstant("SLM_SIZE", dispatchData.maxSlmSize),
            MakeJitConstant("STACK_SIZE", stack_size)
        });
    } else {
        jit.AddConstants({
            MakeJitConstant("DATA_SIZE", dispatchData.dataSize),
            MakeJitConstant("LWS", dispatchData.lws[0]),
            MakeJitConstant("SLM_SIZE", dispatchData.lws[0]),
            MakeJitConstant("STACK_SIZE", dispatchData.itemsNum + 1)
        });
    }
    jit.AddConstant(MakeJitConstant("SUB_GROUP_SIZE", subgroup_size));
    jit.AddConstant(MakeJitConstant("SUBGROUP_BLOCK_SIZE", dispatchData.subgroupBlockSize));
    if (!params.fused_ops.empty() && !feature_axis) {
        switch (params.ov_input_rank) {
            case 1 :
                jit.AddConstant(MakeJitConstant("LAST_DIM", "b"));
                break;
            case 2 :
                jit.AddConstant(MakeJitConstant("LAST_DIM", "f"));
                break;
            case 3 :
                jit.AddConstant(MakeJitConstant("LAST_DIM", "y"));
                break;
            default:
                jit.AddConstant(MakeJitConstant("LAST_DIM", "x"));
                break;
        }

        std::vector<std::string> idx_order;
        if (params.inputs[0].GetDims().size() == 5) {
            idx_order = { "(b)", "(f)", "(z)", "(y)", "(x)" };
        } else if (params.inputs[0].GetDims().size() <= 4) {
            idx_order = { "(b)", "(f)", "(y)", "(x)" };
        } else {
            OPENVINO_THROW("rms_bfyx_opt doesn't support 5D or higher dims.");
        }

        const bool has_dynamic_quantize = has_dynamic_quantize_post_op(params);
        const auto fused_output_type = has_dynamic_quantize ? Datatype::F32 : params.outputs[0].GetDType();
        auto conf = FusedOpsConfiguration("", idx_order, "normalized", fused_output_type, 1);
        jit.Merge(MakeFusedOpsJitConstants(params, { conf }));
        if (has_dynamic_quantize) {
            const auto rms_staging_dt = params.inputs[0].GetDType();
            const auto dq_input_dt = get_last_post_op_dtype(params, rms_staging_dt);
            jit.Merge(MakeTypeJitConstants(rms_staging_dt, "DQ_FUSED_IN"));
            jit.Merge(MakeTypeJitConstants(dq_input_dt, "DQ_FUSED_OUT"));
            jit.AddConstant(MakeJitConstant("HAS_DYNAMIC_QUANTIZE", "1"));
            jit.AddConstant(MakeJitConstant("OUTPUT1", get_dq_it(params)->output_tensors[1]));
            if (has_i8_dq_post_op(params)) {
                const size_t group_size = get_i8_dq_group_size(params);
                const auto& dq = *get_dq_it(params);
                const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*dq.op_params).attrs;
                jit.AddConstants({
                    // DQ_I8_GROUP_SIZE selects the i8 pass in the kernel source.
                    MakeJitConstant("DQ_I8_GROUP_SIZE", group_size),
                    MakeJitConstant("NUM_QUANT_GROUPS", dispatchData.dataSize / group_size),
                    MakeJitConstant("QUANT_OUTPUT_MAX", "127"),
                    // Same floor as the standalone dynamic_quantize kernels use for the block amax.
                    MakeJitConstant("QUANT_INPUT_MIN_ABS", "0.003h"),
                });
                // The asymmetric weight path needs the i32 sum of each block's quantized values.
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
    }

    return jit;
}

RMSKernelBase::DispatchData RMSKernelBfyxOpt::SetDefault(const rms_params& params) const {
    DispatchData dispatchData;
    const auto& input = params.inputs[0];

    dispatchData.maxSlmSize = get_max_lws(params);
    if (!params.has_dynamic_tensors()) {
        // data size to be processed within a LWG
        if (is_feature_axis_normalization(params)) {
            dispatchData.dataSize = input.Feature().v;
            dispatchData.dataCount = input.Batch().v * input.Z().v * input.Y().v * input.X().v;
        } else {
            switch (params.ov_input_rank) {
            case 1:
                dispatchData.dataSize = input.Batch().v;
                dispatchData.dataCount = 1;
                break;
            case 2:
                dispatchData.dataSize = input.Feature().v;
                dispatchData.dataCount = input.Batch().v;
                break;
            case 3:
                dispatchData.dataSize = input.Y().v;
                dispatchData.dataCount = input.Batch().v * input.Feature().v;
                break;
            default:
                dispatchData.dataSize = input.X().v;
                dispatchData.dataCount = input.Batch().v * input.Feature().v * input.Z().v * input.Y().v;
                break;
            }
        }
        dispatchData.gws[0] = 1;
        dispatchData.gws[1] = dispatchData.dataCount;
        dispatchData.gws[2] = 1;

        dispatchData.lws[0] = 1;
        dispatchData.lws[1] = 1;
        dispatchData.lws[2] = 1;

        auto item_num_and_lws = get_item_num_and_lws(params, dispatchData.dataSize);
        dispatchData.itemsNum = item_num_and_lws.first;
        dispatchData.lws[0] = item_num_and_lws.second;
        dispatchData.gws[0] = dispatchData.lws[0];
        dispatchData.leftovers = dispatchData.dataSize % dispatchData.lws[0];

        if (dispatchData.itemsNum >> 3) {
            dispatchData.subgroupBlockSize = 8;
        } else if (dispatchData.itemsNum >> 2) {
            dispatchData.subgroupBlockSize = 4;
        } else if (dispatchData.itemsNum >> 1) {
            dispatchData.subgroupBlockSize = 2;
        } else {
            dispatchData.subgroupBlockSize = 1;
        }
    } else {
        dispatchData.subgroupBlockSize = 8;
    }
    if (has_i8_dq_post_op(params)) {
        // One sub group per block: one element per WI per iteration, so block writes are off.
        dispatchData.subgroupBlockSize = 1;
    }
    if (has_dynamic_quantize_post_op(params)) {
        OPENVINO_ASSERT((has_i8_dq_post_op(params) || dispatchData.subgroupBlockSize != 1) &&
                        dispatchData.leftovers == 0 && subgroup_size == 16);
    }
    return dispatchData;
}

bool RMSKernelBfyxOpt::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const rms_params& params = static_cast<const rms_params&>(p);
    // An int8 output is only ever published by the fused symmetric int8 quantize pass.
    if (params.outputs[0].GetDType() == Datatype::INT8 && !has_i8_dq_post_op(params)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    const bool feature_axis = is_feature_axis_normalization(params);
    const auto in_layout = params.inputs[0].GetLayout();
    if (in_layout != DataLayout::bfyx && in_layout != DataLayout::bfzyx && !feature_axis) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (params.elementwise_affine) {
        const auto& gamma = params.inputs[1];

        if (!gamma.is_dynamic()) {
            size_t data_size = gamma.LogicalSize();
            // The feature axis reads gamma scalar per lane; only the row-major path block-reads it.
            if (!feature_axis && data_size != 1 && data_size < subgroup_size) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
        }
    }

    if (has_i8_dq_post_op(params)) {
        // Block must divide the row and fit one work group; prepare_primitive_fusing mirrors this.
        const auto& input = params.inputs[0];
        const size_t group_size = get_i8_dq_group_size(params);
        // Must match SetDefault's row mapping: rank 2 -> feature, rank 3 -> y.
        size_t row_size = 0;
        if (params.ov_input_rank == 2) {
            row_size = input.Feature().v;
        } else if (params.ov_input_rank == 3) {
            row_size = input.Y().v;
        }
        const bool block_is_served = group_size >= 32 && group_size % subgroup_size == 0 && group_size / subgroup_size <= max_i8_dq_items_num &&
                                     group_size <= row_size && row_size % group_size == 0;
        const size_t lws = block_is_served ? (row_size / group_size) * subgroup_size : 0;
        const auto& dq = *get_dq_it(params);
        const auto& dq_attrs = dynamic_cast<const kernel_selector::dynamic_quantize_fuse_params&>(*dq.op_params).attrs;
        const auto unpadded = [](const DataTensor& t) {
            return std::all_of(t.GetDims().begin(), t.GetDims().end(), [](const auto& d) {
                return !d.pad.is_dynamic && d.pad.before == 0 && d.pad.after == 0;
            });
        };
        const auto dq_input_dt = get_last_post_op_dtype(params, input.GetDType());
        const bool supported = !params.has_dynamic_tensors() && dq_input_dt == input.GetDType() && block_is_served && lws <= get_max_lws(params) &&
                               dq.output_tensors.size() == (dq_attrs.precomputed_reduction ? 3U : 2U) && unpadded(input) && unpadded(params.outputs[0]);
        if (!supported) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }
    return true;
}

KernelsData RMSKernelBfyxOpt::GetKernelsData(const Params& params) const {
    return GetCommonKernelsData(params);
}

KernelsPriority RMSKernelBfyxOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_7;
}
}  // namespace kernel_selector
