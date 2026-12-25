// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "intel_gpu/runtime/extension_registry.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <tuple>
#include <unordered_set>

#include "openvino/core/except.hpp"
#include "openvino/core/so_extension.hpp"
#include "openvino/op/util/multi_subgraph_base.hpp"
#include "openvino/pass/manager.hpp"

namespace ov::intel_gpu {

ext::GpuArch to_ext_gpu_arch(cldnn::gpu_arch arch) {
    switch (arch) {
    case cldnn::gpu_arch::gen9:
        return ext::GpuArch::GEN9;
    case cldnn::gpu_arch::gen11:
        return ext::GpuArch::GEN11;
    case cldnn::gpu_arch::xe_lp:
        return ext::GpuArch::XE_LP;
    case cldnn::gpu_arch::xe_hp:
        return ext::GpuArch::XE_HP;
    case cldnn::gpu_arch::xe_hpg:
        return ext::GpuArch::XE_HPG;
    case cldnn::gpu_arch::xe_hpc:
        return ext::GpuArch::XE_HPC;
    case cldnn::gpu_arch::xe2:
        return ext::GpuArch::XE2;
    case cldnn::gpu_arch::xe3:
        return ext::GpuArch::XE3;
    case cldnn::gpu_arch::xe3p:
        return ext::GpuArch::XE3P;
    default:
        return ext::GpuArch::UNKNOWN;
    }
}

ext::DeviceCaps make_ext_device_caps(const cldnn::device_info& info, bool use_cm, bool cm_jit_supported) {
    ext::DeviceCaps caps;
    caps.arch = to_ext_gpu_arch(info.arch);
    caps.supports_fp16 = info.supports_fp16;
    caps.supports_bf16 = info.supports_bf16;
    caps.supports_immad = info.supports_immad;
    caps.use_cm = use_cm;
    caps.cm_jit_supported = use_cm && cm_jit_supported;
    caps.device_name = info.dev_name;
    return caps;
}

void validate_extension_registry(const cldnn::ExecutionConfig& config, const ExtensionContext& ext_ctx) {
    if (config.get_enable_runtime_extension_passes() && !ext_ctx.pass_error.empty()) {
        OPENVINO_THROW("[GPU] Runtime extension passes are enabled (ENABLE_RUNTIME_EXTENSION_PASSES) but the registered "
                       "pass set is incomplete: ",
                       ext_ctx.pass_error);
    }
}

namespace {

struct StagedKernel {
    ov::DiscreteTypeInfo op_type;
    std::shared_ptr<const ext::IGpuKernelProvider> provider;
    std::string provider_id;
};

/**
 * @brief Per-extension staging area handed to GpuExtension::bind(): it only records the entries of one extension.
 * Nothing reaches the registry unless the whole extension is committed.
 */
class Staging final : public ext::IGpuExtensionRegistry {
public:
    bool register_provider(const ov::DiscreteTypeInfo& op_type,
                           std::shared_ptr<const ext::IGpuKernelProvider> provider,
                           std::string& error) override {
        if (!provider) {
            error = "null kernel provider";
            return false;
        }
        if (op_type.name == nullptr) {
            error = "kernel provider has no operation type name";
            return false;
        }
        const auto id = provider->provider_id();
        if (id.empty()) {
            error = std::string("kernel provider of operation type '") + op_type.name + "' has an empty provider id";
            return false;
        }
        if (op_types.count(op_type)) {
            error = std::string("operation type '") + op_type.name + "' is registered twice by the same extension";
            return false;
        }
        if (!provider_ids.insert(id).second) {
            error = "provider id '" + id + "' is registered twice by the same extension";
            return false;
        }
        op_types.insert(op_type);
        kernels.push_back({op_type, std::move(provider), id});
        return true;
    }

    bool register_pass(ext::GpuPassDescriptor desc, std::string& error) override {
        if (desc.name.empty()) {
            error = "pass has an empty name";
            return false;
        }
        if (desc.stage != ext::GpuPassStage::PRE_GPU_TRANSFORMATIONS) {
            error = "pass '" + desc.name + "' uses an unsupported stage " + std::to_string(static_cast<uint32_t>(desc.stage));
            return false;
        }
        if (!desc.register_fn) {
            error = "pass '" + desc.name + "' has no register function";
            return false;
        }
        if (!pass_names.insert(desc.name).second) {
            error = "pass '" + desc.name + "' is registered twice by the same extension";
            return false;
        }
        passes.push_back(std::move(desc));
        return true;
    }

    std::vector<StagedKernel> kernels;
    std::vector<ext::GpuPassDescriptor> passes;

private:
    std::set<ov::DiscreteTypeInfo> op_types;
    std::set<std::string> provider_ids;
    std::set<std::string> pass_names;
};

/// @brief Joins the names of the extensions that claimed one key into the `a`, `b` and `c` form of a diagnostic.
std::string join_claimants(const std::vector<size_t>& claimants, const std::vector<std::string>& extension_names) {
    std::string joined;
    for (size_t i = 0; i < claimants.size(); i++) {
        if (i != 0) {
            joined += i + 1 == claimants.size() ? " and " : ", ";
        }
        joined += extension_names[claimants[i]];
    }
    return joined;
}

/// @brief Appends the extension index `claimant` unless it is already listed: the same extension may claim one key
/// through several kernels, which is not a conflict, and the first-seen order is kept. Claimants are deduplicated by
/// the committed extension index, not by its name: two distinct extensions that report the same type info name are two
/// claimants of the key, and dropping one of them would hide a real conflict.
void add_claimant(std::vector<size_t>& claimants, size_t claimant) {
    if (std::find(claimants.begin(), claimants.end(), claimant) == claimants.end()) {
        claimants.push_back(claimant);
    }
}

/// @brief One kernel of a committed extension, kept until every extension has been scanned so that the conflicts are
/// resolved independently of the load order.
struct KernelClaim {
    ov::DiscreteTypeInfo op_type;
    std::string provider_id;
    std::shared_ptr<const ext::IGpuKernelProvider> provider;
    size_t ext_index = 0;  // index into the committed extension names
};

/// @brief Binds one extension into `staging`. Returns an empty string on success, otherwise why it cannot be committed.
std::string bind_extension(const ext::GpuExtension& extension, Staging& staging) {
    // Binding is foreign code: an exception thrown by it is reported as an error and never escapes create().
    try {
        std::string bind_error;
        if (!extension.bind(staging, bind_error)) {
            return "failed to register kernel providers or passes: " + (bind_error.empty() ? "no reason reported" : bind_error);
        }
        const char* hash = extension.content_hash();
        if (!staging.passes.empty() && (hash == nullptr || hash[0] == '\0')) {
            return "registers passes but reports an empty content hash";
        }
        return {};
    } catch (const std::exception& e) {
        return std::string("threw an exception while binding: ") + e.what();
    } catch (...) {
        return "threw an unknown exception while binding";
    }
}

}  // namespace

GpuExtensionRegistry::GpuExtensionRegistry() = default;

GpuExtensionRegistry::Ptr GpuExtensionRegistry::create(const std::vector<ov::Extension::Ptr>& extensions,
                                                      std::string* error,
                                                      std::string* pass_error) {
    if (extensions.empty()) {
        return nullptr;
    }
    std::shared_ptr<GpuExtensionRegistry> registry(new GpuExtensionRegistry());
    std::unordered_set<const ov::Extension*> seen_extensions;
    std::vector<std::string> errors;
    // The subset of `errors` that says that the registered pass set may be incomplete: a failed binding (the extension
    // may have declared passes) or a pass name claimed by several extensions.
    std::vector<std::string> pass_errors;
    // Kernels of the extensions that were committed, in load order, with the index of the extension that registered
    // them. Conflicts are resolved over this whole set once every extension has been scanned, so the outcome never
    // depends on the load order.
    std::vector<KernelClaim> claims;
    std::vector<std::string> extension_names;
    // One entry per committed extension, in load order: its content hash and staged passes. The passes are committed only
    // after every extension has been bound, because whether a pass name is claimed twice is known only then.
    struct CommittedPasses {
        const char* content_hash = nullptr;
        std::vector<ext::GpuPassDescriptor> passes;
    };
    std::vector<CommittedPasses> committed_passes;
    for (const auto& ext : extensions) {
        auto ext_obj = ext;
        if (auto so_ext = std::dynamic_pointer_cast<ov::detail::SOExtension>(ext_obj)) {
            ext_obj = so_ext->extension();
        }
        // The same extension may be reported more than once (e.g. by the core and by a plugin): bind it only once.
        if (!ext_obj || !seen_extensions.insert(ext_obj.get()).second) {
            continue;
        }
        auto gpu_ext = ov::as_type_ptr<ext::GpuExtension>(ext_obj);
        if (!gpu_ext) {
            continue;
        }
        // Each extension is bound and committed on its own: a failing one is skipped, the healthy ones stay usable.
        const std::string ext_name = gpu_ext->get_type_info().name;

        // Bind into a staging area first: a failing extension must not leave anything behind in the registry.
        Staging staging;
        if (auto bind_error = bind_extension(*gpu_ext, staging); !bind_error.empty()) {
            const std::string message = "runtime extension " + ext_name + " " + bind_error;
            errors.push_back(message);
            pass_errors.push_back(message);
            continue;
        }

        // The staged kernels of a committed extension take part in the conflict resolution below, together with the
        // kernels of every other committed extension.
        const size_t ext_index = extension_names.size();
        extension_names.push_back(ext_name);
        for (auto& kernel : staging.kernels) {
            claims.push_back({kernel.op_type, kernel.provider_id, std::move(kernel.provider), ext_index});
        }
        committed_passes.push_back({gpu_ext->content_hash(), std::move(staging.passes)});
        registry->m_owners.push_back(ext);
    }

    // Passes are not keyed by an operation, so a pass name claimed by several extensions has no owner: every pass of
    // each involved extension is dropped (the passes of one extension may depend on each other) while its kernels stay
    // usable. The claimants are collected over every committed extension first, so no load order wins.
    std::map<std::string, std::vector<size_t>> pass_claimants;
    for (size_t i = 0; i < committed_passes.size(); ++i) {
        for (const auto& pass : committed_passes[i].passes) {
            add_claimant(pass_claimants[pass.name], i);
        }
    }
    std::set<size_t> without_passes;
    for (const auto& entry : pass_claimants) {
        if (entry.second.size() > 1) {
            without_passes.insert(entry.second.begin(), entry.second.end());
            const std::string message = "pass '" + entry.first + "' is registered by runtime extensions " +
                                        join_claimants(entry.second, extension_names) + ": none of their passes is used";
            errors.push_back(message);
            pass_errors.push_back(message);
        }
    }
    for (size_t i = 0; i < committed_passes.size(); ++i) {
        if (without_passes.count(i) != 0) {
            continue;
        }
        for (auto& pass : committed_passes[i].passes) {
            registry->m_passes.push_back({committed_passes[i].content_hash, pass.name, pass.stage, pass.priority, std::move(pass.register_fn)});
        }
    }

    // Resolve the conflicts over every committed kernel. An operation type or a provider id claimed by several
    // extensions is conflicted, and so is the partner key of every kernel that touches a conflicted key: a kernel is
    // only committed when both of its keys are claimed by one extension, so no key ever resolves to a kernel whose
    // partner key does not. Consequently no extension wins silently, while the other kernels of those extensions stay
    // usable. The claimant lists are collected in one pass over all kernels, so a third claimant is named and the
    // outcome is independent of the load order.
    std::map<ov::DiscreteTypeInfo, std::vector<size_t>> type_claimants;
    std::map<std::string, std::vector<size_t>> id_claimants;
    for (const auto& claim : claims) {
        add_claimant(type_claimants[claim.op_type], claim.ext_index);
        add_claimant(id_claimants[claim.provider_id], claim.ext_index);
    }
    const auto is_disputed = [](const auto& entry) {
        return entry.second.size() > 1;
    };
    // Pass A: the keys claimed by more than one extension, each reported once together with its root cause.
    std::set<ov::DiscreteTypeInfo> disputed_types;
    std::set<std::string> disputed_ids;
    for (const auto& entry : type_claimants) {
        if (is_disputed(entry)) {
            disputed_types.insert(entry.first);
        }
    }
    for (const auto& entry : id_claimants) {
        if (is_disputed(entry)) {
            disputed_ids.insert(entry.first);
        }
    }
    for (const auto& entry : type_claimants) {
        if (disputed_types.count(entry.first) == 0) {
            continue;
        }
        const std::string message = std::string("operation type '") + entry.first.name +
                                    "' is registered by runtime extensions " + join_claimants(entry.second, extension_names);
        registry->m_conflicted_types[entry.first] = message;
        errors.push_back(message);
    }
    for (const auto& entry : id_claimants) {
        if (disputed_ids.count(entry.first) == 0) {
            continue;
        }
        const std::string message = "provider id '" + entry.first + "' is registered by runtime extensions " +
                                    join_claimants(entry.second, extension_names);
        registry->m_conflicted_ids[entry.first] = message;
        errors.push_back(message);
    }
    // Pass B: the partner keys. A key that is not disputed itself but only belongs to a disputed one is unavailable as
    // a consequence of the pass A conflict rather than on its own: its diagnostic names the disputed key it follows
    // from and stays out of `errors`, so that every root cause is reported exactly once.
    for (const auto& claim : claims) {
        if (disputed_types.count(claim.op_type) == 0 && disputed_ids.count(claim.provider_id) != 0) {
            registry->m_conflicted_types[claim.op_type] =
                std::string("operation type '") + claim.op_type.name + "' is unavailable: its " +
                registry->m_conflicted_ids.at(claim.provider_id);
        }
        if (disputed_ids.count(claim.provider_id) == 0 && disputed_types.count(claim.op_type) != 0) {
            registry->m_conflicted_ids[claim.provider_id] =
                "provider id '" + claim.provider_id + "' is unavailable: its " + registry->m_conflicted_types.at(claim.op_type);
        }
    }
    // Pass C: only the kernels whose two keys are available are committed.
    for (const auto& claim : claims) {
        if (registry->m_conflicted_types.count(claim.op_type) != 0 || registry->m_conflicted_ids.count(claim.provider_id) != 0) {
            continue;
        }
        registry->m_by_type.emplace(claim.op_type, claim.provider);
        registry->m_by_id.emplace(claim.provider_id, claim.provider);
    }

    const auto join_errors = [](const std::vector<std::string>& messages) {
        std::string joined;
        for (const auto& e : messages) {
            joined += (joined.empty() ? "" : "; ") + e;
        }
        return joined;
    };
    if (error != nullptr && !errors.empty()) {
        *error = join_errors(errors);
    }
    if (pass_error != nullptr && !pass_errors.empty()) {
        *pass_error = join_errors(pass_errors);
    }
    // Only a registry without a single healthy extension is withheld; failures of the others are reported in `error`.
    if (registry->m_owners.empty()) {
        return nullptr;
    }
    // The execution order does not depend on the registration order: (priority, name) is a total order, names are unique.
    std::sort(registry->m_passes.begin(), registry->m_passes.end(), [](const RegisteredPass& a, const RegisteredPass& b) {
        return std::tie(a.priority, a.name) < std::tie(b.priority, b.name);
    });
    return registry;
}

std::string GpuExtensionRegistry::pass_fingerprint() const {
    if (m_passes.empty()) {
        return {};
    }
    // FNV-1a (64 bit): stable across runs and platforms, unlike std::hash.
    uint64_t hash = 14695981039346656037ull;
    const auto mix_byte = [&hash](unsigned char c) {
        hash ^= c;
        hash *= 1099511628211ull;
    };
    const auto mix = [&mix_byte](const std::string& s) {
        for (const unsigned char c : s) {
            mix_byte(c);
        }
        // '\0' termination of every component prevents "ab" + "c" colliding with "a" + "bc".
        mix_byte('\0');
    };
    // The passes are in execution order (priority, name): changing a priority changes the fingerprint.
    for (const auto& pass : m_passes) {
        mix(pass.ext_hash);
        mix(pass.name);
        mix(std::to_string(pass.priority));
        // The stage selects where the pass runs: moving a pass between stages must invalidate the cache too.
        mix_byte(static_cast<uint8_t>(pass.stage));
    }
    char buffer[17];
    std::snprintf(buffer, sizeof(buffer), "%016llx", static_cast<unsigned long long>(hash));
    return buffer;
}

std::shared_ptr<const ext::IGpuKernelProvider> GpuExtensionRegistry::find_provider(const ov::DiscreteTypeInfo& op_type) const {
    auto it = m_by_type.find(op_type);
    return it == m_by_type.end() ? nullptr : it->second;
}

std::shared_ptr<const ext::IGpuKernelProvider> GpuExtensionRegistry::find_provider(const std::string& provider_id) const {
    auto it = m_by_id.find(provider_id);
    return it == m_by_id.end() ? nullptr : it->second;
}

std::string GpuExtensionRegistry::conflict_error(const ov::DiscreteTypeInfo& op_type) const {
    auto it = m_conflicted_types.find(op_type);
    return it == m_conflicted_types.end() ? std::string{} : it->second;
}

std::string GpuExtensionRegistry::conflict_error(const std::string& provider_id) const {
    auto it = m_conflicted_ids.find(provider_id);
    return it == m_conflicted_ids.end() ? std::string{} : it->second;
}

bool GpuExtensionRegistry::run_passes(ext::GpuPassStage stage, const std::shared_ptr<ov::Model>& model, const ext::GpuPassContext& ctx) const {
    ov::pass::Manager manager("GPU:RuntimeExtension");
    const bool any = register_passes(stage, manager, ctx);
    if (any) {
        manager.run_passes(model);
    }
    return any;
}

bool GpuExtensionRegistry::register_passes(ext::GpuPassStage stage, ov::pass::Manager& manager, const ext::GpuPassContext& ctx) const {
    bool any = false;
    for (const auto& pass : m_passes) {
        if (pass.stage == stage) {
            pass.fn(manager, ctx);
            any = true;
        }
    }
    return any;
}

bool model_has_extension_op(const ov::Model& model, const ExtensionContext& ext_ctx) {
    if (!ext_ctx.registry) {
        return false;
    }
    for (const auto& op : model.get_ops()) {
        if (ext_ctx.registry->find_provider(op->get_type_info())) {
            return true;
        }
        if (const auto multi_subgraph_op = ov::as_type_ptr<ov::op::util::MultiSubGraphOp>(op)) {
            for (const auto& body : multi_subgraph_op->get_functions()) {
                if (model_has_extension_op(*body, ext_ctx)) {
                    return true;
                }
            }
        }
    }
    return false;
}

}  // namespace ov::intel_gpu
