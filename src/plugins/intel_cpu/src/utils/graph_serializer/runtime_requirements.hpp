// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "config.h"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

static constexpr uint64_t runtime_requirements_magic = 0x4F564350555F5252ULL;  // "OVCPU_RR" in ASCII
static constexpr uint64_t runtime_requirements_max_size = 4096;

/**
 * @brief Builds the runtime requirements descriptor of a compiled model.
 *
 * The descriptor lists what the blob depends on, so that it can be reused on other CPUs when possible:
 *   meta=2.0;ov=<producer version>;arch=<cpu architecture>;caps=<host capabilities>
 *
 * - ov   - <major>.<minor>.<patch> version of the OpenVINO that produced the blob. The major and minor versions must
 *          equal the ones of the runtime, the patch version may differ (see is_openvino_version_compatible()).
 * - arch - CPU architecture of the producer. Must match.
 * - caps - host capabilities the graph needs to load and run, derived per CPU node type of each op; each op requires
 *          only what it really uses. "ov." capabilities are checked with the OpenVINO CPU feature detection, "dnnl."
 *          capabilities with oneDNN. Examples: ov.avx2 for RMS and GatedResidual, ov.amx_bf16 for LLMMLP and
 *          QKVProjection, dnnl.avx2 for compressed matmuls on x86_64 (plus ov.avx2 for FullyConnectedCompressed),
 *          ov.dotprod for compressed matmuls and int8 snippets matmuls on arm64, ov.sve for PagedAttention on arm64,
 *          bf16 / f16 for bf16 / f16 data of a node that can not handle it without that hardware support (e.g.
 *          Convolution, MatMul, Softmax, an f16 snippets matmul; not e.g. Input, Convert, Gather or Reshape). A
 *          snippets Subgraph needs dnnl.avx2 on x86_64, dnnl.asimd on arm64 and ov.rvv on riscv64. Ops unknown to the
 *          plugin (custom extension ops) need dnnl.exact_isa.<hash>: exactly the producer's oneDNN ISA.
 *
 * The blob carries no platform identity: a blob produced on another CPU is accepted whenever the requirements are met.
 *
 * @param model  Transformed model which is serialized into the blob.
 * @param config Configuration the model was transformed with.
 */
std::string build_runtime_requirements(const std::shared_ptr<const ov::Model>& model, const Config& config);

/**
 * @brief Checks the runtime requirements descriptor against the current runtime and host.
 * @return Empty string if compatible, otherwise the reason of incompatibility.
 */
std::string check_runtime_requirements(const std::string& requirements);

bool is_runtime_requirements_compatible(const std::string& requirements);

/**
 * @brief Stores the producer's resolved inference precision, dynamic quantization group size and host capabilities in
 * the rt_info of the model that is serialized into the blob.
 */
void store_producer_info(ov::Model& model, const Config& config);

/**
 * @brief Applies the inference precision stored by store_producer_info() to the import config.
 *
 * The transformed graph was built for that precision (e.g. the bf16-only passes), so it wins over the importing host's
 * default and over the import config. A stored bf16 / f16 falls back to f32 on a host without such hardware support,
 * as an explicitly requested one does. No-op for blobs without the stored precision.
 *
 * @return The explicitly requested precision (as resolved on this host) if it differs from the applied one, so that
 *         the caller can warn that the request is ignored; std::nullopt otherwise.
 */
std::optional<ov::element::Type> apply_producer_precision(const ov::Model& model, Config& config);

/**
 * @brief Applies the dynamic quantization group size stored by store_producer_info() to the import config.
 *
 * It shapes the transformed graph (e.g. compressed FullyConnected kept for KleidiAI on arm64 only with per-token
 * quantization), so it wins over the import config, as the stored inference precision does. No-op for blobs without
 * the stored value.
 *
 * @return The explicitly requested group size if it differs from the applied one; std::nullopt otherwise.
 */
std::optional<uint64_t> apply_producer_dynamic_quantization(const ov::Model& model, Config& config);

/**
 * @brief Capabilities of the current host that the producer of the blob did not have. Non-empty means that the blob
 * runs here, but may be slower than a model compiled on this host (e.g. fusions the producer could not apply).
 */
std::vector<std::string> capabilities_missing_on_producer(const ov::Model& model);

/**
 * @brief Checks that an OpenVINO version (<major>.<minor>.<patch>, or a build number
 * <major>.<minor>.<patch>[.<tweak>]-<build>-<build info>) has the same major and minor version as the runtime.
 */
bool is_openvino_version_compatible(std::string_view version);

}  // namespace ov::intel_cpu
