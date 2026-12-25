// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "intel_gpu/runtime/device_info.hpp"
#include "intel_gpu/runtime/execution_config.hpp"
#include "intel_gpu/runtime/extension_context.hpp"
#include "openvino/core/extension.hpp"
#include "openvino/core/model.hpp"
#include "openvino/runtime/extension/gpu_extension_api.hpp"

namespace ov::intel_gpu {

/// @brief Maps the plugin GPU architecture to the extension SPI enumeration.
ext::GpuArch to_ext_gpu_arch(cldnn::gpu_arch arch);

/// @brief Device capabilities exposed to runtime extensions.
ext::DeviceCaps make_ext_device_caps(const cldnn::device_info& info, bool use_cm, bool cm_jit_supported);

/// @brief Fails fast when the final config (defaults + user properties) requests runtime extension passes but the
/// registered pass set may be incomplete: an extension failed to bind (it may have declared passes) or a pass name is
/// claimed by several extensions. A kernel conflict is not a pass problem and does not fail this check: the affected
/// kernels are unavailable and report it where they are used. Compilations that do not request extension passes are
/// unaffected by a broken extension. The single check of every entry point that can run extension passes (compile /
/// import / query_model and the batch size heuristics that transform the model).
void validate_extension_registry(const cldnn::ExecutionConfig& config, const ExtensionContext& ext_ctx);

/**
 * @brief Immutable snapshot of the GPU runtime extensions registered in an ov::Core.
 *
 * Built from ICore::get_extensions_copy(): each ext::GpuExtension registers its kernel providers and plugin-side passes
 * in bind(). Binding is transactional per extension: an extension that fails to bind or registers a pass name twice
 * leaves no partial entry behind and does not affect the healthy ones. An operation type or provider id claimed by
 * several extensions is conflicted: no extension serves it and conflict_error() reports it, the other entries of those
 * extensions stay usable. A pass name claimed by several extensions makes all the passes of the involved extensions
 * unavailable, while their kernels stay usable: no load order wins. A conflict is resolved independently of the load
 * order. The
 * registry keeps the extension objects alive for as long as it is referenced (e.g. by a compiled model) and implements
 * no registration interface, so it cannot be modified after creation.
 */
class GpuExtensionRegistry final {
public:
    using Ptr = std::shared_ptr<const GpuExtensionRegistry>;

    /// @brief Builds a registry snapshot of the healthy extensions. Returns nullptr if nothing was committed: no GPU
    /// extension is given or every one of them failed. `*error` (if not null) describes every failing extension, also
    /// when the returned registry is not null; without failures it is left untouched. `*pass_error` (if not null) is set
    /// the same way, but only when the registered pass set may be incomplete (a failed binding or a pass name claimed by
    /// several extensions); it stays untouched otherwise.
    static Ptr create(const std::vector<ov::Extension::Ptr>& extensions,
                      std::string* error = nullptr,
                      std::string* pass_error = nullptr);

    std::shared_ptr<const ext::IGpuKernelProvider> find_provider(const ov::DiscreteTypeInfo& op_type) const;
    std::shared_ptr<const ext::IGpuKernelProvider> find_provider(const std::string& provider_id) const;

    /// @brief Diagnostic of an operation type / provider id claimed by more than one extension, empty if there is no
    /// conflict. A conflicted key has no provider (find_provider() returns nullptr): the first loaded extension never wins
    /// silently, the users of the key have to fail with this message.
    std::string conflict_error(const ov::DiscreteTypeInfo& op_type) const;
    std::string conflict_error(const std::string& provider_id) const;

    /// @brief Runs passes registered for `stage` on the model. Returns true if any pass was run.
    bool run_passes(ext::GpuPassStage stage, const std::shared_ptr<ov::Model>& model, const ext::GpuPassContext& ctx) const;

    /// @brief Registers passes for `stage` into an existing manager. Returns true if any pass was registered.
    bool register_passes(ext::GpuPassStage stage, ov::pass::Manager& manager, const ext::GpuPassContext& ctx) const;

    bool has_passes() const {
        return !m_passes.empty();
    }

    /**
     * @brief Fingerprint of the registered passes in their actual execution order ((priority, name), independent of the
     * registration order): FNV-1a-64 over the (extension content hash, pass name, priority, stage) tuples, each component
     * terminated by '\0' so that a plain concatenation cannot collide. Empty if no pass is registered.
     *
     * Exposed through the plugin caching property GPU_RUNTIME_EXTENSION_PASS_FINGERPRINT so cache_dir keys isolate
     * compilations with different extension pass sets without diverging the compiled blob format.
     */
    std::string pass_fingerprint() const;

private:
    /// @brief One committed pass: the extension content hash it came from, its name, stage, priority and register function.
    struct RegisteredPass {
        std::string ext_hash;
        std::string name;
        ext::GpuPassStage stage = ext::GpuPassStage::PRE_GPU_TRANSFORMATIONS;
        int32_t priority = 0;
        ext::GpuPassRegisterFn fn;
    };

    GpuExtensionRegistry();

    std::map<ov::DiscreteTypeInfo, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_type;
    std::map<std::string, std::shared_ptr<const ext::IGpuKernelProvider>> m_by_id;
    // Keys claimed by several extensions: removed from the tables above, the value names the conflicting extensions.
    std::map<ov::DiscreteTypeInfo, std::string> m_conflicted_types;
    std::map<std::string, std::string> m_conflicted_ids;
    // Sorted by (priority, name): the execution order, and therefore part of pass_fingerprint()
    std::vector<RegisteredPass> m_passes;
    std::vector<ov::Extension::Ptr> m_owners;
};

/// @brief True if the model (including MultiSubGraphOp bodies) contains an op served by a registered kernel provider.
bool model_has_extension_op(const ov::Model& model, const ExtensionContext& ext_ctx);

}  // namespace ov::intel_gpu
