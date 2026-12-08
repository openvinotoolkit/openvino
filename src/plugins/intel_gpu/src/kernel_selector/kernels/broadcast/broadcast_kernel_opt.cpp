// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "broadcast_kernel_opt.h"

#include <numeric>
#include <vector>

#include "kernel_selector_utils.h"

namespace kernel_selector {

static constexpr size_t kOptVecSize = 8;
static constexpr size_t kMinXForOpt = 32;
static constexpr size_t kBatchRepeatInputBytesThreshold = 16 * 1024;
static constexpr size_t kWIsPerRow = 32;
static constexpr size_t kMinRowLenForYXSwap = 256;
// cl_intel_subgroups block writes to global memory require a 16-byte-aligned pointer.
static constexpr size_t kBlockWriteAlignBytes = 16;

ParamsKey BroadcastKernelOpt::GetSupportedKey() const {
    ParamsKey k;
    // The kernel only needs the data size (no per-element cast), so accept any type.
    // Note: EnableDifferentTypes() is deliberately NOT set, so the params-key rejects
    // input dtype != output dtype — that broadcast-with-convert case stays on the ref kernel.
    k.EnableAllInputDataType();
    k.EnableAllOutputDataType();

    k.EnableInputLayout(DataLayout::bfyx);
    k.EnableInputLayout(DataLayout::bfzyx);
    k.EnableInputLayout(DataLayout::bfwzyx);

    k.EnableOutputLayout(DataLayout::bfyx);
    k.EnableOutputLayout(DataLayout::bfzyx);
    k.EnableOutputLayout(DataLayout::bfwzyx);

    k.EnableTensorOffset();
    k.EnableTensorPitches();
    k.EnableBatching();
    k.EnableDynamicShapesSupport();

    return k;
}

namespace {

// Optimization decisions for the opt kernel. For static shapes these are
// computed from actual sizes; for dynamic shapes only the always-safe baseline
// (plain vstore8 path) is used.
struct OptChoices {
    size_t batch_repeat = 1;
    bool is_x_broadcast = false;
    bool x_broadcast_block_write = false;
    size_t num_rows = 0;
    size_t out_x = 0;
};

bool IsRowBlockWriteAligned(size_t row_len, Datatype dt) {
    return (row_len * BytesPerElement(dt)) % kBlockWriteAlignBytes == 0;
}

OptChoices PickStaticChoices(const broadcast_params& p) {
    const auto& input = p.inputs[0];
    const auto& output = p.outputs[0];

    OptChoices c;
    c.out_x = output.X().v;
    c.is_x_broadcast = (input.X().v == 1) && (output.X().v > 1);

    // Skip batch_repeat for X-broadcast — input is already tiny per row.
    if (!c.is_x_broadcast) {
        const size_t input_bytes = input.LogicalSize() * BytesPerElement(input.GetDType());
        if (input.Batch().v == 1 && output.Batch().v > 1 && input_bytes > kBatchRepeatInputBytesThreshold) {
            c.batch_repeat = output.Batch().v;
        }
    }
    const size_t dispatch_batch = output.Batch().v / c.batch_repeat;
    c.num_rows = output.Y().v * output.Z().v * output.W().v * output.Feature().v * dispatch_batch;
    // Block-write path: handles aligned 128-element chunks plus a scalar tail.
    // Gate requires X >= 128 to make the block-write loop meaningful; smaller X
    // takes the vstore8 splat path which is fine for tiny rows.
    //
    // intel_sub_group_block_write to global memory requires a 16-byte-aligned base address;
    // the HW silently rounds a misaligned base down, corrupting output. Two conditions:
    //  - output must be contiguous & offset-0 (no padding/buffer offset), and
    //  - every row base (row * out_x elements) must be 16-byte aligned. Since row can be
    //    any value, this holds for all rows iff one row's byte-width is a multiple of 16:
    //    (out_x * BytesPerElement) % 16 == 0. i64 needs even X; f32/i32 need X % 4 == 0;
    //    f16 needs X % 8 == 0; i8/u8 need X % 16 == 0. Otherwise fall back to the vstore8 splat path.
    const bool output_contiguous = !output.PitchesDifferFromLogicalDims() && output.GetFirstElementOffset() == 0;
    const bool row_aligned = IsRowBlockWriteAligned(c.out_x, output.GetDType());
    c.x_broadcast_block_write = c.is_x_broadcast && (c.out_x >= 128) && output_contiguous && row_aligned;
    return c;
}

// A last-axis expand such as rank-3 [M, N, 1] -> [M, N, K] maps to bfyx with X == 1 on both sides and a
// Y-broadcast, which the ref kernel writes element by element. With no padding this is memory-equivalent
// to the X-broadcast splat once Y and X are swapped, so it can take the vectorized splat path.
// The splat path runs one work-group per row, while the ref kernel spreads the long Y axis over many
// work-items, so the swap is only taken when there are enough rows to occupy every compute unit, and
// when each row is long and aligned enough to stay on the block-write path; otherwise ref is faster.
bool IsSwappableYSplat(const broadcast_params& p) {
    if (p.has_dynamic_tensors() || p.is_explicit_mode) {
        return false;
    }
    const auto& input = p.inputs[0];
    const auto& output = p.outputs[0];
    const auto is_unpadded_bfyx = [](const DataTensor& t) {
        return t.GetLayout() == DataLayout::bfyx && !t.PitchesDifferFromLogicalDims() && t.GetFirstElementOffset() == 0;
    };
    if (!is_unpadded_bfyx(input) || !is_unpadded_bfyx(output)) {
        return false;
    }
    if (input.X().v != 1 || output.X().v != 1 || input.Y().v != 1) {
        return false;
    }
    const size_t num_rows = output.Batch().v * output.Feature().v;
    const size_t row_len = output.Y().v;
    return num_rows >= p.engineInfo.computeUnitsCount && row_len >= kMinRowLenForYXSwap && IsRowBlockWriteAligned(row_len, output.GetDType());
}

// The swapped params have output Y == 1, so they never match IsSwappableYSplat again.
broadcast_params SwapYXForSplat(const broadcast_params& p) {
    broadcast_params swapped = p;
    swapped.inputs[0].SwapXY();
    swapped.outputs[0].SwapXY();
    return swapped;
}

CommonDispatchData ComputeDispatch(const OptChoices& c) {
    CommonDispatchData dispatchData;
    if (c.x_broadcast_block_write) {
        dispatchData.gws = {16, c.num_rows, 1};
        dispatchData.lws = {16, 1, 1};
    } else {
        const size_t work_items_per_row = (c.out_x + kOptVecSize - 1) / kOptVecSize;
        const size_t gws_x = std::min(work_items_per_row, kWIsPerRow);
        dispatchData.gws = {gws_x, c.num_rows, 1};
        dispatchData.lws = {gws_x, 1, 1};
    }
    return dispatchData;
}

}  // namespace

// The X-broadcast block-write path compiles the kernel with intel_reqd_sub_group_size(16)
// and uses DT_OUTPUT_BLOCK_WRITE8, so advertise the sub-group requirements. Without this
// the impl could be selected on a device lacking sub-group support and fail at JIT-compile
// time instead of falling back to the ref kernel.
DeviceFeaturesKey BroadcastKernelOpt::get_required_device_features_key(const Params& params) const {
    auto k = get_common_subgroups_device_features_key(params);
    k.requires_subgroups();
    k.requires_reqd_subgroup_size();
    return k;
}

bool BroadcastKernelOpt::Validate(const Params& params) const {
    const auto& p = static_cast<const broadcast_params&>(params);
    if (IsSwappableYSplat(p)) {
        return Validate(SwapYXForSplat(p));
    }
    const auto& input = p.inputs[0];
    const auto& output = p.outputs[0];

    if (input.GetLayout() != output.GetLayout()) {
        return false;
    }

    if (!p.fused_ops.empty()) {
        return false;
    }

    // This kernel does pure value-broadcast with no type cast. Broadcast-with-convert
    // (input dtype != output dtype) is handled by the ref kernel via TO_OUTPUT_TYPE.
    // The params-key already routes mismatches to ref (this kernel does not enable
    // different_types); this guard makes that invariant explicit.
    if (input.GetDType() != output.GetDType()) {
        return false;
    }

    // The kernel maps output axis i directly to input axis i (no permutation). Two distinct
    // cases can violate that, so both guards are required:
    //  1. Numpy mode with broadcast_axes set (e.g. {2}) produces a permuted input_order like
    //     [1,2,0,3] — caught by the identity check below.
    //  2. Explicit mode (axes_mapping set) leaves broadcast_axes empty, so input_order looks
    //     like identity [0,1,2,...], but canonicalize_shapes places the input dim elsewhere —
    //     caught by the is_explicit_mode flag.
    if (p.is_explicit_mode) {
        return false;
    }

    std::vector<uint16_t> identity_order(p.input_order.size());
    std::iota(identity_order.begin(), identity_order.end(), 0);
    if (p.input_order != identity_order) {
        return false;
    }

    if (input.is_dynamic() || output.is_dynamic()) {
        // Dynamic numpy-mode: the kernel processes one output row (X) per work-group and
        // broadcasts outer dims via per-row modulo. It has no Y-blocking, so for a Y-only
        // broadcast the ref kernel is faster. Only opt-in when we can STATICALLY PROVE the
        // beneficial shape, otherwise defer to ref:
        //  - Y must be statically known and equal (not a Y-broadcast). If Y is dynamic we
        //    cannot rule out a Y-broadcast at compile time -> regression risk -> reject.
        //  - X is accepted when it is not statically known (resolved at runtime by the
        //    kernel's INPUT0_SIZE_X == 1 branch), or when it either matches or is a 1->N
        //    broadcast — the only numpy-valid options. Any other statically known X is a
        //    non-row-coherent pattern -> reject.
        const bool y_known = !input.Y().is_dynamic && !output.Y().is_dynamic;
        if (!y_known || input.Y().v != output.Y().v) {
            return false;
        }

        const bool x_known = !input.X().is_dynamic && !output.X().is_dynamic;
        return !x_known || input.X().v == output.X().v || input.X().v == 1;
    }

    if (output.X().v < kMinXForOpt) {
        return false;
    }

    // X-broadcast splat: input.X==1, output.X>=32.
    bool is_x_broadcast = (input.X().v == 1) && (output.X().v > 1);
    if (is_x_broadcast) {
        return true;
    }

    // Standard vectorized path requires X dimensions to match.
    if (input.X().v != output.X().v) {
        return false;
    }

    // Don't use opt kernel for Y-only broadcast — ref kernel's Y-blocking is faster
    bool is_y_only_broadcast = (input.Batch().v == output.Batch().v) && (input.Feature().v == output.Feature().v) && (input.Y().v != output.Y().v);
    if (is_y_only_broadcast) {
        return false;
    }

    // Only use opt kernel when batch-repeat gives benefit (large input, batch broadcast)
    // Otherwise ref kernel is faster due to lower per-element overhead
    const size_t input_bytes = input.LogicalSize() * BytesPerElement(input.GetDType());
    const bool has_batch_repeat = (input.Batch().v == 1) && (output.Batch().v > 1) && (input_bytes > kBatchRepeatInputBytesThreshold);
    return has_batch_repeat;
}

KernelsPriority BroadcastKernelOpt::GetKernelsPriority(const Params& /*params*/) const {
    return FORCE_PRIORITY_8;
}

void BroadcastKernelOpt::GetUpdateDispatchDataFunc(KernelData& kd) const {
    kd.update_dispatch_data_func = [](const Params& params, KernelData& kd) {
        const auto& prim_params = static_cast<const broadcast_params&>(params);
        // For dynamic shapes, the kernel was JIT-compiled with the safe baseline
        // (BATCH_REPEAT=1, IS_X_BROADCAST=0, X_BROADCAST_BLOCK_WRITE=0). Recompute
        // num_rows from runtime shapes; do not enable size-dependent optimizations.
        OptChoices c;
        const auto& output = prim_params.outputs[0];
        c.out_x = output.X().v;
        c.num_rows = output.Y().v * output.Z().v * output.W().v * output.Feature().v * output.Batch().v;
        const auto dispatchData = ComputeDispatch(c);
        OPENVINO_ASSERT(kd.kernels.size() == 1, "[GPU] Invalid kernels size for update dispatch data func");
        kd.kernels[0].params.workGroups.global = dispatchData.gws;
        kd.kernels[0].params.workGroups.local = dispatchData.lws;
        kd.kernels[0].skip_execution = KernelData::SkipKernelExecution(prim_params);
    };
}

KernelsData BroadcastKernelOpt::GetKernelsData(const Params& params) const {
    assert(params.GetType() == KernelType::BROADCAST);

    const auto& prim_params = static_cast<const broadcast_params&>(params);

    if (!Validate(params)) {
        return {};
    }

    if (IsSwappableYSplat(prim_params)) {
        return GetKernelsData(SwapYXForSplat(prim_params));
    }

    OptChoices choices;
    if (!prim_params.has_dynamic_tensors()) {
        choices = PickStaticChoices(prim_params);
    } else {
        // Safe baseline for dynamic shapes; final num_rows recomputed at dispatch time.
        choices.batch_repeat = 1;
        choices.is_x_broadcast = false;
        choices.x_broadcast_block_write = false;
        choices.num_rows = 1;  // placeholder; update_dispatch_data overwrites
        choices.out_x = 1;
    }

    const auto dispatchData = ComputeDispatch(choices);

    KernelData k_data = KernelData::Default<broadcast_params>(params);
    GetUpdateDispatchDataFunc(k_data);

    auto cldnn_jit = MakeBaseParamsJitConstants(prim_params);
    cldnn_jit.AddConstant(MakeJitConstant("OPT_VEC_SIZE", kOptVecSize));
    cldnn_jit.AddConstant(MakeJitConstant("BATCH_REPEAT", choices.batch_repeat));
    cldnn_jit.AddConstant(MakeJitConstant("IS_X_BROADCAST", choices.is_x_broadcast ? 1 : 0));
    cldnn_jit.AddConstant(MakeJitConstant("X_BROADCAST_BLOCK_WRITE", choices.x_broadcast_block_write ? 1 : 0));
    auto entry_point = GetEntryPoint(kernelName, prim_params.layerID, params);
    auto jit = CreateJit(kernelName, cldnn_jit, entry_point);

    auto& kernel = k_data.kernels[0];
    FillCLKernelData(kernel,
                     dispatchData,
                     params.engineInfo,
                     kernelName,
                     jit,
                     entry_point,
                     EXE_MODE_DEFAULT,
                     false,
                     false,
                     1,
                     0,
                     1,
                     prim_params.is_shape_agnostic);

    return {k_data};
}
}  // namespace kernel_selector
