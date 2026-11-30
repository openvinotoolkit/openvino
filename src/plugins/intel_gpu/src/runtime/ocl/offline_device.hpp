// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include "device_descriptor.hpp"
#include "intel_gpu/runtime/device.hpp"
#include "intel_gpu/runtime/device_info.hpp"
#include "intel_gpu/runtime/memory_caps.hpp"
#include "openvino/core/except.hpp"

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl.hpp>
#endif

#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace cldnn {
namespace ocl {

// Device restored from an enumeration-time descriptor; no cl::Device.
class offline_device : public device {
public:
    offline_device(const device_info& info, const device_probes& probes, std::vector<uint8_t> onednn_device_info = {})
        : _info(info)
        , _probes(probes)
        , _onednn_device_info(std::move(onednn_device_info))
        , _mem_caps(info.supports_usm
                        ? std::vector<allocation_type>{allocation_type::cl_mem, allocation_type::usm_host,
                                                       allocation_type::usm_shared, allocation_type::usm_device}
                        : std::vector<allocation_type>{allocation_type::cl_mem}) {}

    const device_info& get_info() const override { return _info; }
    memory_capabilities get_mem_caps() const override { return _mem_caps; }
    void initialize() override {}
    bool is_initialized() const override { return true; }
    bool is_same(const device::ptr other) override { return this == other.get(); }
    void set_mem_caps(const memory_capabilities& memory_capabilities) override { _mem_caps = memory_capabilities; }

    const std::vector<uint8_t>& onednn_device_info() const { return _onednn_device_info; }
    const device_probes& probes() const { return _probes; }

private:
    device_info _info;
    device_probes _probes;
    std::vector<uint8_t> _onednn_device_info;
    memory_capabilities _mem_caps;
};

// No fallback profile: a guessed target would change kernel selection.
inline device_info make_offline_device_info(const std::string& descriptor) {
    OPENVINO_ASSERT(!descriptor.empty(),
                    "[GPU] Offline compilation requires a device descriptor. Query it on a machine with "
                    "the target GPU via core.get_property(\"GPU.x\", \"CURRENT_DEVICE_DESCRIPTOR\") and pass "
                    "it back through COMPILATION_DEVICE_DESCRIPTOR.");
    const auto rt = deserialize_runtime(descriptor);
    OPENVINO_ASSERT(rt == get_runtime_cache_tag(), "[GPU] Device descriptor was exported by the '", rt,
                    "' runtime, but this library is '", get_runtime_cache_tag(), "'");
    return deserialize_device_info(descriptor);
}

#ifdef ENABLE_ONEDNN_FOR_GPU
inline std::string onednn_fingerprint() {
    const auto* v = dnnl::version();
    std::ostringstream os;
    os << v->major << "." << v->minor << "." << v->patch << "+" << (v->hash ? v->hash : "");
    return os.str();
}
#endif

inline std::vector<uint8_t> make_offline_onednn_device_info(const std::string& descriptor) {
    auto blob = deserialize_onednn_device_info(descriptor);
#ifdef ENABLE_ONEDNN_FOR_GPU
    if (!blob.empty()) {
        auto produced_by = deserialize_onednn_version(descriptor);
        OPENVINO_ASSERT(produced_by == onednn_fingerprint(),
                        "[GPU] Device descriptor carries a oneDNN device_info from '", produced_by,
                        "' but this build links oneDNN '", onednn_fingerprint(), "'");
    }
#endif
    return blob;
}

inline std::string offline_ocloc_target(const device_info& info) {
    std::ostringstream os;
    os << info.gfx_ver.major << "." << static_cast<unsigned>(info.gfx_ver.minor) << "."
       << static_cast<unsigned>(info.gfx_ver.revision);
    return os.str();
}

}  // namespace ocl
}  // namespace cldnn
