// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "megakernel/manifest/parse.hpp"

namespace intel_npu::megakernel::manifest_detail {

void parseTarget(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    const auto& target = key(root, "target", "target");
    m.deviceKey = text(key(target, "device_key", "target"), "target.device_key");
    m.tiles = u32(key(target, "tiles", "target"), "target.tiles");
    m.shavesPerTile = u32(key(target, "shaves_per_tile", "target"), "target.shaves_per_tile");
    m.workers = u32(key(target, "workers", "target"), "target.workers");
    if (target.contains("cmx_budget_bytes")) {
        m.cmxBudgetBytes = u32(target.at("cmx_budget_bytes"), "target.cmx_budget_bytes");
    }
    // Required: a package without it would hand the compiler every barrier and the kernels' own barrier writes would be
    // dropped (DEVICE_LOST), so a package exported before the field existed is refused here instead of on the device.
    m.firstKernelBarrier = u32(key(target, "first_kernel_barrier", "target"), "target.first_kernel_barrier");
    if (m.firstKernelBarrier > 64) {
        bad("target.first_kernel_barrier", "must be at most 64");
    }
    if (m.tiles == 0 || m.shavesPerTile == 0 || m.tiles > 64 || m.shavesPerTile > 64 ||
        m.workers != m.tiles * m.shavesPerTile) {
        bad("target", "tiles/shaves_per_tile must be 1..64 and workers = tiles x shaves_per_tile");
    }
    if (m.cmxBudgetBytes == 0) {
        bad("target.cmx_budget_bytes", "is not set: the kernels are compiled with the CMX they were planned with");
    }
}

void parseStatus(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    const auto& status = key(root, "status", "status");
    m.statusSlotBytes = u32(key(status, "slot_bytes", "status"), "status.slot_bytes");
    m.statusProfileBytes = u32(key(status, "profile_bytes", "status"), "status.profile_bytes");
    if (status.contains("trace_bytes")) {
        m.statusTraceBytes = u32(status.at("trace_bytes"), "status.trace_bytes");
    }
    m.statusOk = u32(key(status, "ok", "status"), "status.ok");
    if (status.contains("cmx_error")) {
        m.statusCmx = u32(status.at("cmx_error"), "status.cmx_error");
    }
    if (m.statusSlotBytes < 16 || m.statusSlotBytes % 4 != 0 || m.statusProfileBytes % 4 != 0 ||
        m.statusTraceBytes % 4 != 0 || m.statusProfileBytes > (64u << 20) || m.statusTraceBytes > (64u << 20)) {
        bad("status",
            "slot_bytes must be >= 16, slot/profile/trace bytes multiples of 4, profile/trace at most 64 MiB");
    }
}

void parseLimits(Context& ctx) {
    const value& root = ctx.root;
    Manifest& m = ctx.m;
    const auto& limits = key(root, "limits", "limits");
    m.vocab = u32(key(limits, "vocab", "limits"), "limits.vocab");
    m.maxSeq = u32(key(limits, "max_seq", "limits"), "limits.max_seq");
    // version 3: a launch takes the tokens of a request whatever their number (its kernel chunks them), so no max_tokens
    if (m.version == 3) {
        if (limits.contains("max_tokens")) {
            bad("limits.max_tokens", "is not in version 3 (a launch takes the whole request)");
        }
        m.maxTokens = m.maxSeq;
    } else {
        m.maxTokens = u32(key(limits, "max_tokens", "limits"), "limits.max_tokens");
    }
    if (m.vocab == 0 || m.maxSeq == 0 || m.maxTokens == 0 || m.vocab > INT32_MAX || m.maxSeq > INT32_MAX) {
        bad("limits", "vocab, max_seq and max_tokens must be 1..2^31-1");
    }
    m.logitsRows = limits.contains("logits_rows") ? u32(limits.at("logits_rows"), "limits.logits_rows") : m.vocab;
    if (m.logitsRows == 0 || m.logitsRows > m.vocab) {
        bad("limits.logits_rows", "must be 1..vocab");
    }
    m.modelVocab = limits.contains("model_vocab") ? u32(limits.at("model_vocab"), "limits.model_vocab") : m.vocab;
    if (m.modelVocab == 0 || m.modelVocab > m.vocab) {
        bad("limits.model_vocab", "must be 1..vocab");
    }
}

}  // namespace intel_npu::megakernel::manifest_detail
