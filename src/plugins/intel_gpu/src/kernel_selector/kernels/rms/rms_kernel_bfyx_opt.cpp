// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "rms_kernel_bfyx_opt.h"

#include <algorithm>
#include <string>

#include "dynamic_quantize/dynamic_quantize_kernel_params.h"
#include "kernel_selector_utils.h"

namespace {
enum class RmsDqMode { NONE = 0, MXFP8 = 1, INT8_BLOCK = 2, INT8_GS128 = 3, INT8_PER_TOKEN = 4 };

std::vector<kernel_selector::fused_operation_desc>::const_iterator get_dq_it(const kernel_selector::rms_params& params) {
    return std::find_if(params.fused_ops.begin(), params.fused_ops.end(), [](const kernel_selector::fused_operation_desc& f) {
        return f.GetType() == kernel_selector::KernelType::DYNAMIC_QUANTIZE;
    });
}

bool has_dynamic_quantize_post_op(const kernel_selector::rms_params& params) {
    return get_dq_it(params) != params.fused_ops.end();
}

RmsDqMode get_rms_dq_mode(const kernel_selector::rms_params& params) {
    const auto dq_it = get_dq_it(params);
    if (dq_it == params.fused_ops.end() || std::next(dq_it) != params.fused_ops.end()) {
        return RmsDqMode::NONE;
    }
    const auto dq_p = dq_it->GetOpParams<kernel_selector::dynamic_quantize_fuse_params>();
    if (dq_p == nullptr) {
        return RmsDqMode::NONE;
    }
    const auto& attrs = dq_p->attrs;
    const uint64_t gs = attrs.group_sizes.empty() ? 0 : attrs.group_sizes.back();
    if (attrs.scale_dt == ov::element::f8e8m0 && gs == 32) {
        return RmsDqMode::MXFP8;
    }
    // Static graphs with a fixed group size use one sub group per block. Per-token quantization, dynamic-shape
    // graphs with group size 128 and the residual-add pattern use the per work item register cache.
    if (attrs.quantization_dt == ov::element::i8 && attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
        gs != UINT64_MAX && !params.has_residual_input && !params.emit_residual_sum &&
        (gs != 128 || !(params.has_dynamic_tensors() || params.dq_dynamic_node))) {
        return RmsDqMode::INT8_BLOCK;
    }
    if (attrs.quantization_dt == ov::element::i8 && attrs.scale_dt == ov::element::f16 &&
        attrs.quantization_type == ov::op::internal::DynamicQuantize::QuantizationType::Symmetric &&
        attrs.output_storage_type == ov::op::internal::DynamicQuantize::OutputStorageType::Planar && !attrs.group_sizes.empty() &&
        std::all_of(attrs.group_sizes.begin(), attrs.group_sizes.end() - 1, [](uint64_t g) {
            return g == 1;
        })) {
        if (gs == 128 && (!attrs.precomputed_reduction || attrs.precomputed_reduction_dt == ov::element::i32)) {
            return RmsDqMode::INT8_GS128;
        }
        if (gs == UINT64_MAX && !attrs.precomputed_reduction) {
            return RmsDqMode::INT8_PER_TOKEN;
        }
    }
    return RmsDqMode::NONE;
}

bool tensor_has_padding(const kernel_selector::DataTensor& t) {
    for (const auto& dim : t.GetDims()) {
        if (dim.pad.is_dynamic || dim.pad.before != 0 || dim.pad.after != 0) {
            return true;
        }
    }
    return false;
}

size_t get_block_dq_group_size(const kernel_selector::rms_params& params) {
    return get_dq_it(params)->GetOpParams<kernel_selector::dynamic_quantize_fuse_params>()->attrs.group_sizes.back();
}

kernel_selector::Datatype get_last_post_op_dtype(const kernel_selector::rms_params& params) {
    auto dt = params.inputs[0].GetDType();
    for (const auto& fused_op : params.fused_ops) {
        if (fused_op.GetType() != kernel_selector::KernelType::REORDER && fused_op.GetType() != kernel_selector::KernelType::DYNAMIC_QUANTIZE) {
            dt = fused_op.output_tensors[0].GetDType();
        }
    }
    return dt;
}

size_t get_subgroup_block_size(size_t items_num) {
    if (items_num >> 3) {
        return 8;
    } else if (items_num >> 2) {
        return 4;
    } else if (items_num >> 1) {
        return 2;
    }
    return 1;
}
}  // namespace

namespace kernel_selector {
static constexpr size_t subgroup_size = 16;
// Upper bound of the per work item register cache of the block quantizer.
static constexpr size_t max_block_dq_items_num = 64;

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
static std::pair<size_t, size_t> get_item_num_and_lws(const rms_params& params, size_t data_size) {
    size_t lws = 1;
    size_t itemsNum = data_size;
    const auto& input = params.inputs[0];
    auto local_mem_per_wi = 2 * BytesPerElement(input.GetDType());
    auto max_lws = std::min(params.engineInfo.maxWorkGroupSize, params.engineInfo.maxLocalMemSize / local_mem_per_wi);

    const auto dq_mode = get_rms_dq_mode(params);
    if (dq_mode == RmsDqMode::MXFP8) {
        while ((itemsNum > 8 || lws < itemsNum) && (2 * lws <= max_lws)) {
            if ((itemsNum / 2) % 2 == 1) {
                break;
            }
            lws *= 2;
            itemsNum /= 2;
        }
        return {itemsNum, lws};
    }

    // One block per sub group, one work group covers the whole row.
    if (dq_mode == RmsDqMode::INT8_BLOCK) {
        const size_t per_wi = get_block_dq_group_size(params) / subgroup_size;
        // Unserved rows stay on the trivial dispatch; Validate rejects them.
        if (per_wi != 0 && per_wi <= max_block_dq_items_num && data_size % per_wi == 0 && data_size / per_wi <= max_lws) {
            return {per_wi, data_size / per_wi};
        }
        return {itemsNum, lws};
    }

    if (dq_mode == RmsDqMode::INT8_GS128 || dq_mode == RmsDqMode::INT8_PER_TOKEN) {
        for (size_t cand_lws : {size_t{256}, size_t{128}, size_t{64}, size_t{32}, size_t{16}}) {
            if (cand_lws <= max_lws && (data_size % (cand_lws * 8)) == 0 && (data_size / cand_lws) <= 32) {
                return {data_size / cand_lws, cand_lws};
            }
        }
        const size_t groups_128 = data_size / 128;
        const size_t max_sg_16 = std::min<size_t>({max_lws / subgroup_size, size_t{16}, groups_128});
        for (size_t num_sg = max_sg_16; num_sg >= 1; --num_sg) {
            if ((groups_128 % num_sg) == 0 && (groups_128 / num_sg) * 8 <= 32) {
                const size_t cand_lws = num_sg * subgroup_size;
                return {data_size / cand_lws, cand_lws};
            }
        }
        const size_t max_sg_32 = std::min<size_t>({max_lws / subgroup_size, size_t{32}, groups_128});
        for (size_t num_sg = max_sg_32; num_sg >= 1; --num_sg) {
            if ((groups_128 % num_sg) == 0) {
                const size_t cand_lws = num_sg * subgroup_size;
                return {data_size / cand_lws, cand_lws};
            }
        }
        return {data_size / subgroup_size, subgroup_size};
    }

    if (data_size <= 8192) {
        max_lws = std::min<size_t>(max_lws, 256);
    }

    while ((itemsNum > 8 || lws < itemsNum || (lws < subgroup_size && data_size >= 4 * subgroup_size && (data_size % (2 * lws) == 0))) &&
           (2 * lws <= max_lws)) {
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
    k.EnableOutputDataType(Datatype::INT8);
    k.EnableOutputDataType(Datatype::INT32);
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

    // Check for any padding (dynamic or static) on input/output dimensions.
    // The flat addressing path (data_idx * data_size) assumes contiguous memory,
    // which breaks when padding introduces gaps between slices (e.g., from in-place crop).
    // Switch to per-dimension indexed addressing via get_input_index() in that case.
    const bool has_padding = tensor_has_padding(params.inputs[0]);
    const bool has_output_padding = tensor_has_padding(params.outputs[0]);

    if (has_padding) {
        jit.AddConstant(MakeJitConstant("HAS_PADDING", 1));
    }
    if (has_output_padding) {
        jit.AddConstant(MakeJitConstant("HAS_OUTPUT_PADDING", 1));
    }

    size_t subgroup_block_size = dispatchData.subgroupBlockSize;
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
        bool is_static_data_size = !data_size.empty() && std::isdigit(static_cast<unsigned char>(data_size[0])) != 0;
        if (is_static_data_size && !has_padding && !feature_axis) {
            const size_t static_ds = static_cast<size_t>(std::stoull(data_size));
            auto [items_ct, lws_ct] = get_item_num_and_lws(params, static_ds);
            subgroup_block_size = get_subgroup_block_size(items_ct);
            jit.AddConstants({MakeJitConstant("DATA_SIZE", static_ds),
                              MakeJitConstant("LWS", lws_ct),
                              MakeJitConstant("LWS_IS_STATIC", 1),
                              MakeJitConstant("SLM_SIZE", std::max<size_t>(1, lws_ct / subgroup_size)),
                              MakeJitConstant("STACK_SIZE", items_ct + 1)});
        } else {
            size_t stack_size = 33;
            if (is_static_data_size) {
                const size_t static_ds = static_cast<size_t>(std::stoull(data_size));
                const size_t items_ct = get_item_num_and_lws(params, static_ds).first;
                stack_size = items_ct + 1;
                subgroup_block_size = get_subgroup_block_size(items_ct);
            }
            jit.AddConstants({MakeJitConstant("DATA_SIZE", data_size),
                              MakeJitConstant("LWS", lws_0),
                              MakeJitConstant("LWS_IS_STATIC", 0),
                              MakeJitConstant("SLM_SIZE", std::max<size_t>(1, dispatchData.maxSlmSize / subgroup_size)),
                              MakeJitConstant("STACK_SIZE", stack_size)});
        }
    } else {
        jit.AddConstants({MakeJitConstant("DATA_SIZE", dispatchData.dataSize),
                          MakeJitConstant("LWS", dispatchData.lws[0]),
                          MakeJitConstant("LWS_IS_STATIC", 1),
                          MakeJitConstant("SLM_SIZE", std::max<size_t>(1, dispatchData.lws[0] / subgroup_size)),
                          MakeJitConstant("STACK_SIZE", dispatchData.itemsNum + 1)});
    }
    jit.AddConstant(MakeJitConstant("SUB_GROUP_SIZE", subgroup_size));
    jit.AddConstant(MakeJitConstant("SUBGROUP_BLOCK_SIZE", subgroup_block_size));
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

        const auto dq_mode = get_rms_dq_mode(params);
        const bool has_dynamic_quantize = dq_mode != RmsDqMode::NONE;
        const auto fused_output_type = has_dynamic_quantize ? Datatype::F32 : params.outputs[0].GetDType();
        auto conf = FusedOpsConfiguration("", idx_order, "normalized", fused_output_type, 1);
        jit.Merge(MakeFusedOpsJitConstants(params, { conf }));
        if (has_dynamic_quantize) {
            const auto dq_it = get_dq_it(params);
            const size_t residual_sum_output_count = params.emit_residual_sum ? 1 : 0;
            const size_t dq_parameter_outputs = params.outputs.size() > residual_sum_output_count ? params.outputs.size() - residual_sum_output_count : 0;
            jit.AddConstant(MakeJitConstant("HAS_DYNAMIC_QUANTIZE", "1"));
            if (dq_parameter_outputs < 2 && dq_it->output_tensors.size() >= 2) {
                jit.AddConstant(MakeJitConstant("OUTPUT1", dq_it->output_tensors[1]));
            }
            const bool dq_has_precomp_reduction =
                (dq_mode == RmsDqMode::INT8_GS128 || dq_mode == RmsDqMode::INT8_BLOCK) && (dq_parameter_outputs >= 3 || dq_it->output_tensors.size() >= 3);
            if (dq_has_precomp_reduction && dq_parameter_outputs < 3 && dq_it->output_tensors.size() >= 3) {
                jit.AddConstant(MakeJitConstant("OUTPUT2", dq_it->output_tensors[2]));
            }
            jit.AddConstant(MakeJitConstant("DQ_HAS_PRECOMPUTED_REDUCTION", dq_has_precomp_reduction ? 1 : 0));
            const size_t skip_threshold =
                (dq_mode == RmsDqMode::INT8_GS128 || dq_mode == RmsDqMode::INT8_PER_TOKEN) ? static_cast<size_t>(params.dq_skip_threshold) : size_t{0};
            jit.AddConstant(MakeJitConstant("DQ_SKIP_THRESHOLD", skip_threshold));
            jit.Merge(MakeTypeJitConstants(params.unfused_output_dt, "UNFUSED_OUTPUT"));
            jit.AddConstant(MakeJitConstant("DQ_MODE_MXFP8", dq_mode == RmsDqMode::MXFP8 ? 1 : 0));
            jit.AddConstant(MakeJitConstant("DQ_MODE_INT8_GS128", dq_mode == RmsDqMode::INT8_GS128 ? 1 : 0));
            jit.AddConstant(MakeJitConstant("DQ_MODE_INT8_PER_TOKEN", dq_mode == RmsDqMode::INT8_PER_TOKEN ? 1 : 0));
            if (dq_mode == RmsDqMode::MXFP8 || dq_mode == RmsDqMode::INT8_BLOCK) {
                // Round the RMS result to the unfused RMS storage type before the post ops.
                jit.Merge(MakeTypeJitConstants(params.inputs[0].GetDType(), "DQ_FUSED_IN"));
            }
            if (dq_mode == RmsDqMode::INT8_BLOCK) {
                const size_t group_size = get_block_dq_group_size(params);
                jit.Merge(MakeTypeJitConstants(get_last_post_op_dtype(params), "DQ_FUSED_OUT"));
                jit.AddConstants({
                    // DQ_I8_GROUP_SIZE selects the block pass in the kernel source.
                    MakeJitConstant("DQ_I8_GROUP_SIZE", group_size),
                    MakeJitConstant("NUM_QUANT_GROUPS", dispatchData.dataSize / group_size),
                    MakeJitConstant("QUANT_OUTPUT_MAX", "127"),
                    // Same floor as the standalone dynamic_quantize kernels use for the block amax.
                    MakeJitConstant("QUANT_INPUT_MIN_ABS", "0.003h"),
                });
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

        dispatchData.subgroupBlockSize = get_subgroup_block_size(dispatchData.itemsNum);
    } else {
        dispatchData.subgroupBlockSize = 8;
    }
    const bool block_dq = get_rms_dq_mode(params) == RmsDqMode::INT8_BLOCK;
    if (block_dq) {
        // One element per work item per iteration, so block writes are off.
        dispatchData.subgroupBlockSize = 1;
    }
    if (has_dynamic_quantize_post_op(params)) {
        OPENVINO_ASSERT((block_dq || dispatchData.subgroupBlockSize != 1) && dispatchData.leftovers == 0 && subgroup_size == 16);
    }
    return dispatchData;
}

bool RMSKernelBfyxOpt::Validate(const Params& p) const {
    if (!Parent::Validate(p)) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }

    const rms_params& params = static_cast<const rms_params&>(p);
    const bool feature_axis = is_feature_axis_normalization(params);
    const auto in_layout = params.inputs[0].GetLayout();
    if (in_layout != DataLayout::bfyx && in_layout != DataLayout::bfzyx && !feature_axis) {
        DO_NOT_USE_THIS_KERNEL(p.layerID);
    }
    if (params.has_residual_input || params.emit_residual_sum) {
        if (feature_axis || tensor_has_padding(params.inputs[0])) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        const size_t residual_idx = params.elementwise_affine ? 2 : 1;
        if (!params.has_residual_input || params.inputs.size() <= residual_idx || params.inputs[residual_idx].GetDType() != params.inputs[0].GetDType() ||
            params.inputs[residual_idx].GetLayout() != in_layout || tensor_has_padding(params.inputs[residual_idx])) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (params.emit_residual_sum && (params.outputs.size() < 2 || params.outputs.back().GetDType() != params.inputs[0].GetDType() ||
                                         params.outputs.back().GetLayout() != in_layout || tensor_has_padding(params.outputs.back()))) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
    }
    if (has_dynamic_quantize_post_op(params)) {
        const auto dq_mode = get_rms_dq_mode(params);
        if (dq_mode == RmsDqMode::NONE || feature_axis) {
            DO_NOT_USE_THIS_KERNEL(p.layerID);
        }
        if (dq_mode == RmsDqMode::INT8_GS128 || dq_mode == RmsDqMode::INT8_PER_TOKEN) {
            const bool any_output_padded = std::any_of(params.outputs.begin(), params.outputs.end(), [](const DataTensor& t) {
                return tensor_has_padding(t);
            });
            if (tensor_has_padding(params.inputs[0]) || any_output_padded) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
            const auto& in0 = params.inputs[0];
            Tensor::Dim norm_dim = in0.X();
            switch (params.ov_input_rank) {
            case 1:
                norm_dim = in0.Batch();
                break;
            case 2:
                norm_dim = in0.Feature();
                break;
            case 3:
                norm_dim = in0.Y();
                break;
            default:
                norm_dim = in0.X();
                break;
            }
            if (norm_dim.is_dynamic || norm_dim.v < 128 || (norm_dim.v % 128) != 0) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
            const auto [items_num, lws] = get_item_num_and_lws(params, norm_dim.v);
            if (items_num < 8 || (items_num % 8) != 0 || items_num > 64 || (norm_dim.v % lws) != 0) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
        }
        if (dq_mode == RmsDqMode::INT8_BLOCK) {
            // Block must divide the row and fit one work group; prepare_primitive_fusing mirrors this.
            const auto& input = params.inputs[0];
            const size_t group_size = get_block_dq_group_size(params);
            // Must match SetDefault's row mapping: rank 2 -> feature, rank 3 -> y.
            size_t row_size = 0;
            if (params.ov_input_rank == 2) {
                row_size = input.Feature().v;
            } else if (params.ov_input_rank == 3) {
                row_size = input.Y().v;
            }
            const bool block_is_served = group_size >= 32 && group_size % subgroup_size == 0 && group_size / subgroup_size <= max_block_dq_items_num &&
                                         group_size <= row_size && row_size % group_size == 0;
            const size_t lws = block_is_served ? (row_size / group_size) * subgroup_size : 0;
            const auto& dq = *get_dq_it(params);
            const auto& dq_attrs = dq.GetOpParams<dynamic_quantize_fuse_params>()->attrs;
            const bool supported = !params.has_dynamic_tensors() && get_last_post_op_dtype(params) == input.GetDType() && block_is_served &&
                                   lws <= get_max_lws(params) && dq.output_tensors.size() == (dq_attrs.precomputed_reduction ? 3U : 2U) &&
                                   !tensor_has_padding(input) && !tensor_has_padding(params.outputs[0]);
            if (!supported) {
                DO_NOT_USE_THIS_KERNEL(p.layerID);
            }
        }
    } else if (!params.outputs.empty() && (params.outputs[0].GetDType() == Datatype::INT8 || params.outputs[0].GetDType() == Datatype::INT32)) {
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
    return true;
}

KernelsData RMSKernelBfyxOpt::GetKernelsData(const Params& params) const {
    return GetCommonKernelsData(params);
}

KernelsPriority RMSKernelBfyxOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_7;
}
}  // namespace kernel_selector
