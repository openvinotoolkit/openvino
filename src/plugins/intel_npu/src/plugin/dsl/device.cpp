// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/device.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>

#include "intel_npu/utils/zero/zero_api.hpp"
#include "openvino/core/except.hpp"
#include "openvino/runtime/iasync_infer_request.hpp"
#include "openvino/runtime/icompiled_model.hpp"
#include "openvino/runtime/intel_npu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"
#include "openvino/runtime/shared_buffer.hpp"

namespace intel_npu::dsl {

namespace {

template <class F>
int guard(char* err, std::size_t errSize, F&& f) noexcept {
    try {
        f();
        if (err && errSize) {
            err[0] = 0;
        }
        return 0;
    } catch (const std::exception& e) {
        if (err && errSize) {
            std::snprintf(err, errSize, "%s", e.what());
        }
    } catch (...) {
        if (err && errSize) {
            std::snprintf(err, errSize, "unknown error");
        }
    }
    return -1;
}

}  // namespace

class DslDevice::Impl final {
public:
    // A patched template blob loaded as an NPU model.
    struct Model {
        ov::SoPtr<ov::ICompiledModel> compiled;
    };
    // A request on a model with its input and output: host tensors of the blob's ports, which the runner fills and reads.
    struct Launch {
        ov::SoPtr<ov::ITensor> in, out;
        std::shared_ptr<ov::IAsyncInferRequest> request;
    };

    explicit Impl(DeviceSpec spec) : m_spec(std::move(spec)) {
        OPENVINO_ASSERT(!m_spec.deviceKey.empty() && m_spec.tiles != 0 && m_spec.core, "DSL: the device spec is incomplete");
        m_context = m_spec.core->get_default_context("NPU");
        m_l0 = m_context->get_property().at(ov::intel_npu::l0_context.name()).as<void*>();
    }

    const DeviceSpec& spec() const {
        return m_spec;
    }

    void* mallocShared(std::size_t size) {
        ov::SoPtr<ov::ITensor> t = m_context->create_host_tensor(ov::element::u8, ov::Shape{size});
        void* p = t->data();
        const auto base = deviceBase(p);
        std::lock_guard<std::mutex> lock(m_mutex);
        m_allocs[reinterpret_cast<std::uintptr_t>(p)] = {std::move(t), size, base};
        return p;
    }
    // The address the NPU uses for a pointer inside a mallocShared allocation, or null.
    void* deviceView(void* p) {
        const auto a = reinterpret_cast<std::uintptr_t>(p);
        std::lock_guard<std::mutex> lock(m_mutex);
        auto it = m_allocs.upper_bound(a);
        if (it == m_allocs.begin()) {
            return nullptr;
        }
        --it;
        if (a - it->first >= it->second.size) {
            return nullptr;
        }
        return reinterpret_cast<void*>(it->second.npu + (a - it->first));
    }
    void free(void* p) {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_allocs.erase(reinterpret_cast<std::uintptr_t>(p));
    }

    Model* loadTemplate(const std::uint8_t* blob, std::size_t size) {
        ov::SharedStreamBuffer buffer(blob, size);
        std::istream stream(&buffer);
        auto model = std::make_unique<Model>();
        model->compiled = m_spec.core->import_model(stream, "NPU", ov::AnyMap{{"NPU_IMPORT_RAW_BLOB", true}});
        return model.release();
    }

    Launch* createLaunch(Model& model) {
        const auto& compiled = model.compiled;
        const auto& inPort = compiled->inputs().at(0);
        const auto& outPort = compiled->outputs().at(0);
        auto launch = std::make_unique<Launch>();
        launch->in = m_context->create_host_tensor(inPort.get_element_type(), inPort.get_shape());
        launch->out = m_context->create_host_tensor(outPort.get_element_type(), outPort.get_shape());
        launch->request = compiled->create_infer_request();
        launch->request->set_tensor(inPort, launch->in);
        launch->request->set_tensor(outPort, launch->out);
        return launch.release();
    }

private:
    // zeMemGetAddressRange gives the address the device uses for a host allocation made through the plugin's Level Zero context.
    std::uint64_t deviceBase(void* hostPtr) const {
        void* base = nullptr;
        const auto r = intel_npu::zeMemGetAddressRange(static_cast<ze_context_handle_t>(m_l0), hostPtr, &base, nullptr);
        OPENVINO_ASSERT(r == ZE_RESULT_SUCCESS && base, "DSL: zeMemGetAddressRange failed");
        return reinterpret_cast<std::uint64_t>(base);
    }

    struct Alloc {
        ov::SoPtr<ov::ITensor> tensor;
        std::size_t size;
        std::uint64_t npu;
    };
    DeviceSpec m_spec;
    ov::SoPtr<ov::IRemoteContext> m_context;
    void* m_l0 = nullptr;
    std::mutex m_mutex;
    std::map<std::uintptr_t, Alloc> m_allocs;
};

namespace {

using Impl = DslDevice::Impl;

Impl& dev(void* user) {
    return *static_cast<Impl*>(user);
}

int deviceInfo(void* user, char* key, std::size_t keySize, std::uint32_t* tiles, char* err, std::size_t errSize) {
    return guard(err, errSize, [&] {
        const auto& spec = dev(user).spec();
        OPENVINO_ASSERT(spec.deviceKey.size() + 1 <= keySize, "DSL: the device key does not fit");
        std::memcpy(key, spec.deviceKey.c_str(), spec.deviceKey.size() + 1);
        *tiles = static_cast<std::uint32_t>(spec.tiles);
    });
}

int healthy(void*, char* err, std::size_t errSize) {
    if (err && errSize) {
        err[0] = 0;
    }
    return 0;
}

int mallocShared(void* user, std::size_t bytes, void** out, char* err, std::size_t errSize) {
    return guard(err, errSize, [&] {
        *out = dev(user).mallocShared(bytes);
    });
}

void freeShared(void* user, void* p) noexcept {
    try {
        dev(user).free(p);
    } catch (...) {
    }
}

void* deviceView(void* user, void* p) {
    return dev(user).deviceView(p);
}

int loadTemplate(void* user, const std::uint8_t* blob, std::size_t size, void** out, char* err, std::size_t errSize) {
    return guard(err, errSize, [&] {
        *out = dev(user).loadTemplate(blob, size);
    });
}

void unloadTemplate(void*, void* model) noexcept {
    delete static_cast<Impl::Model*>(model);
}

int createLaunch(void* user,
                 void* model,
                 void** out,
                 void** in,
                 std::size_t* inBytes,
                 void** outBuf,
                 std::size_t* outBytes,
                 char* err,
                 std::size_t errSize) {
    return guard(err, errSize, [&] {
        auto* launch = dev(user).createLaunch(*static_cast<Impl::Model*>(model));
        *out = launch;
        *in = launch->in->data();
        *inBytes = launch->in->get_byte_size();
        *outBuf = launch->out->data();
        *outBytes = launch->out->get_byte_size();
    });
}

void destroyLaunch(void*, void* launch) noexcept {
    delete static_cast<Impl::Launch*>(launch);
}

int runLaunch(void*, void* launch, char* err, std::size_t errSize) {
    return guard(err, errSize, [&] {
        static_cast<Impl::Launch*>(launch)->request->infer();
    });
}

}  // namespace

DslDevice::DslDevice(DeviceSpec spec) : m_impl(std::make_unique<Impl>(std::move(spec))) {
    m_ops.struct_size = sizeof(m_ops);
    m_ops.version = NPUDSL_DEVICE_OPS_VERSION;
    m_ops.user = m_impl.get();
    m_ops.device_info = &deviceInfo;
    m_ops.healthy = &healthy;
    m_ops.malloc_shared = &mallocShared;
    m_ops.free_shared = &freeShared;
    m_ops.device_view = &deviceView;
    m_ops.load_template = &loadTemplate;
    m_ops.unload_template = &unloadTemplate;
    m_ops.create_launch = &createLaunch;
    m_ops.destroy_launch = &destroyLaunch;
    m_ops.run_launch = &runLaunch;
}

DslDevice::~DslDevice() = default;

}  // namespace intel_npu::dsl
