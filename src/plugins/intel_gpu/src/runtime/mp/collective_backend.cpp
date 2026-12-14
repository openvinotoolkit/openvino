// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "mp/collective_backend.hpp"

#include "intel_gpu/runtime/engine_configuration.hpp"
#include "openvino/core/except.hpp"

#ifdef OV_GPU_WITH_ZE_RT
#    include "ze/mp/l0_p2p_backend.hpp"
#endif

namespace cldnn::mp {

namespace {

// A backend this runtime is built without: asking for it tells why rather than "unknown".
class UnbuiltBackend final : public Backend {
public:
    UnbuiltBackend(std::string name, std::string reason) : m_name(std::move(name)), m_reason(std::move(reason)) {}

    const std::string& name() const override {
        return m_name;
    }
    std::string support(const DeviceGroup& /*group*/) const override {
        return m_reason;
    }
    std::shared_ptr<Communicator> create_communicator(const DeviceGroup& /*group*/,
                                                      const RankSetup& /*setup*/,
                                                      const ov::intel_gpu::ExecutionConfig& /*config*/) const override {
        OPENVINO_THROW("[GPU][MP] ", m_reason);
    }

private:
    std::string m_name;
    std::string m_reason;
};

// Every backend the plugin knows, in the order "AUTO" tries them.
const std::vector<const Backend*>& known_backends() {
#ifdef OV_GPU_WITH_ZE_RT
    static const std::vector<const Backend*> backends{&cldnn::ze::mp::l0_p2p()};
#else
    static const UnbuiltBackend l0_p2p{"L0_P2P",
                                       std::string("communication backend L0_P2P needs the Level Zero runtime (GPU_RT_TYPE=ZE), this GPU plugin runs on ") +
                                           (get_default_runtime_type() == runtime_types::sycl ? "SYCL" : "OpenCL")};
    static const std::vector<const Backend*> backends{&l0_p2p};
#endif
    return backends;
}

const Backend* find_backend(const std::string& name) {
    for (const auto* backend : known_backends()) {
        if (backend->name() == name) {
            return backend;
        }
    }
    return nullptr;
}

std::string support_of(const DeviceGroup& group, const Backend& backend) {
    return group.problem.empty() ? backend.support(group) : group.problem;
}

std::string join(const std::vector<std::string>& names) {
    std::string out;
    for (const auto& name : names) {
        out += (out.empty() ? "" : ",") + name;
    }
    return out;
}

}  // namespace

std::vector<std::string> supported_backends(const DeviceGroup& group) {
    std::vector<std::string> names;
    for (const auto* backend : known_backends()) {
        if (support_of(group, *backend).empty()) {
            names.push_back(backend->name());
        }
    }
    return names;
}

std::string backend_support(const DeviceGroup& group, const std::string& backend) {
    if (backend == ov::mp::auto_backend) {
        // Nothing serves the group: report why the preferred backend does not.
        return supported_backends(group).empty() ? support_of(group, *known_backends().front()) : std::string{};
    }
    const auto* found = find_backend(backend);
    if (found == nullptr) {
        return "Unknown communication backend \"" + backend + "\"";
    }
    return support_of(group, *found);
}

const Backend& resolve_backend(const DeviceGroup& group, const std::string& requested) {
    const auto reason = backend_support(group, requested);
    if (!reason.empty()) {
        const auto supported = supported_backends(group);
        OPENVINO_THROW("[GPU][MP] ",
                       reason,
                       "; communication backends available for ",
                       join(group.names),
                       ": ",
                       supported.empty() ? std::string("none") : join(supported));
    }
    return *find_backend(requested == ov::mp::auto_backend ? supported_backends(group).front() : requested);
}

}  // namespace cldnn::mp
