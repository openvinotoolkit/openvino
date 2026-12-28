// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace ov::intel_cpu {

/**
 * @brief Host capabilities a CPU node may require to load and run.
 *
 * A node whose support check or code depends on the host ISA declares what it needs as a list of these capabilities
 * (a static requiredCapabilities() next to its isSupportedOperation()) and checks the list with missing_capabilities()
 * in its own gate. The same list is stored in the runtime requirements of a compiled blob
 * (utils/graph_serializer/runtime_requirements.hpp), so the gate and the requirement of the blob can not diverge.
 *
 * Each capability has exactly one predicate. "ov." capabilities use the OpenVINO CPU feature detection
 * (limited by OV_CPU_MAX_ISA), "dnnl." capabilities use oneDNN (limited by ONEDNN_MAX_CPU_ISA), the others are plugin
 * helpers. The names are stored in blobs: never rename one, add a new name instead.
 */
namespace capability {
constexpr std::string_view bf16 = "bf16";
constexpr std::string_view f16 = "f16";
constexpr std::string_view ov_avx2 = "ov.avx2";
constexpr std::string_view ov_avx512_core = "ov.avx512_core";
constexpr std::string_view ov_amx_bf16 = "ov.amx_bf16";
constexpr std::string_view ov_amx_fp16 = "ov.amx_fp16";
constexpr std::string_view dnnl_avx2 = "dnnl.avx2";
constexpr std::string_view brgemm_bf16 = "brgemm_bf16";
constexpr std::string_view brgemm_f16 = "brgemm_f16";
constexpr std::string_view brgemm_i8 = "brgemm_i8";
constexpr std::string_view fp8_bf16 = "fp8_bf16";
constexpr std::string_view fp8_f16 = "fp8_f16";
constexpr std::string_view dnnl_asimd = "dnnl.asimd";
constexpr std::string_view ov_dotprod = "ov.dotprod";
constexpr std::string_view ov_sve = "ov.sve";
constexpr std::string_view ov_rvv = "ov.rvv";
}  // namespace capability

using Capabilities = std::vector<std::string_view>;

/**
 * @brief Whether the host has the capability; std::nullopt if the name is unknown on this architecture.
 * "dnnl.exact_isa.<hash>" (see exact_isa_capability()) is present iff the hash is the one of this host.
 */
std::optional<bool> has_capability(std::string_view name);

/**
 * @brief The capabilities of the list the host lacks (unknown ones count as lacking), comma-separated; empty if the
 * host has all of them.
 */
std::string missing_capabilities(const Capabilities& required);

/// @brief Every known capability the host has.
std::set<std::string> host_capabilities();

/// @brief "dnnl.exact_isa.<16 hex digits>": exactly the oneDNN ISA of this host (for ops of unknown requirements).
std::string exact_isa_capability();

}  // namespace ov::intel_cpu
