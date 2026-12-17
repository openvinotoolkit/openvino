// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "dsl/device.hpp"

#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

#include "dsl/graph_launcher.hpp"
#include "openvino/core/except.hpp"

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

GraphSpec graphSpecOf(const DeviceSpec& spec) {
    GraphSpec graph;
    graph.deviceKey = spec.deviceKey;
    graph.tiles = spec.tiles;
    graph.shavesPerTile = spec.shavesPerTile;
    graph.scratchBytes = spec.scratchBytes;
    graph.compilerBarriers = spec.compilerBarriers;
    graph.core = spec.core;
    return graph;
}

}  // namespace

class DslDevice::Impl final {
public:
    struct Kernel {
        std::shared_ptr<GraphKernel> graph;
    };
    // The launches of one stream: one context per kernel, made at the kernel's first submit.
    struct Stream {
        std::map<const Kernel*, std::unique_ptr<GraphLaunch>> launches;
    };

    explicit Impl(DeviceSpec deviceSpec) : spec(std::move(deviceSpec)), device(graphSpecOf(spec)) {}

    DeviceSpec spec;
    GraphDevice device;
    std::mutex mutex;
    std::set<Stream*> streams;
};

namespace {

using Impl = DslDevice::Impl;

Impl& dev(void* user) {
    return *static_cast<Impl*>(user);
}

int deviceInfo(void* user, char* key, std::size_t keySize, std::uint32_t* tiles, char* err, std::size_t errSize) {
    return guard(err, errSize, [&] {
        const auto& spec = dev(user).spec;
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
        *out = dev(user).device.allocate(bytes);
    });
}

void freeShared(void* user, void* ptr) {
    try {
        dev(user).device.release(ptr);
    } catch (...) {
    }
}

void* deviceView(void* user, void* ptr) {
    try {
        return reinterpret_cast<void*>(dev(user).device.deviceAddress(ptr));
    } catch (...) {
        return nullptr;  // not a shared allocation
    }
}

int createKernel(void* user,
                 const char* name,
                 const std::uint8_t* elf,
                 std::size_t elfSize,
                 std::uint32_t tiles,
                 std::uint32_t shavesPerTile,
                 void** out,
                 char* err,
                 std::size_t errSize) {
    return guard(err, errSize, [&] {
        auto& self = dev(user);
        OPENVINO_ASSERT((tiles == 0 || tiles == self.spec.tiles) &&
                            (shavesPerTile == 0 || shavesPerTile == self.spec.shavesPerTile),
                        "DSL: every kernel is launched on the model's ",
                        self.spec.tiles,
                        " tiles x ",
                        self.spec.shavesPerTile,
                        " SHAVEs");
        auto kernel = std::make_unique<Impl::Kernel>();
        kernel->graph = self.device.createKernel(name, elf, elfSize);
        *out = kernel.release();
    });
}

void destroyKernel(void* user, void* kernel) {
    auto& self = dev(user);
    std::lock_guard<std::mutex> lock(self.mutex);
    for (auto* stream : self.streams) {
        stream->launches.erase(static_cast<Impl::Kernel*>(kernel));
    }
    delete static_cast<Impl::Kernel*>(kernel);
}

int createStream(void* user, void** out, char* err, std::size_t errSize) {
    return guard(err, errSize, [&] {
        auto& self = dev(user);
        auto stream = std::make_unique<Impl::Stream>();
        std::lock_guard<std::mutex> lock(self.mutex);
        self.streams.insert(stream.get());
        *out = stream.release();
    });
}

void destroyStream(void* user, void* stream) {
    auto& self = dev(user);
    std::lock_guard<std::mutex> lock(self.mutex);
    self.streams.erase(static_cast<Impl::Stream*>(stream));
    delete static_cast<Impl::Stream*>(stream);
}

int submit(void* user,
           void* kernel,
           void* stream,
           void* const* params,
           std::size_t count,
           char* err,
           std::size_t errSize) {
    return guard(err, errSize, [&] {
        auto& self = dev(user);
        auto* k = static_cast<Impl::Kernel*>(kernel);
        auto* s = static_cast<Impl::Stream*>(stream);
        auto it = s->launches.find(k);
        if (it == s->launches.end()) {
            it = s->launches.emplace(k, std::make_unique<GraphLaunch>(self.device, k->graph)).first;
        }
        it->second->run(std::vector<void*>(params, params + count));
    });
}

int wait(void*, void*, char* err, std::size_t errSize) {
    if (err && errSize) {
        err[0] = 0;
    }
    return 0;  // every launch is synchronous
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
    m_ops.create_kernel = &createKernel;
    m_ops.destroy_kernel = &destroyKernel;
    m_ops.create_stream = &createStream;
    m_ops.destroy_stream = &destroyStream;
    m_ops.submit = &submit;
    m_ops.wait = &wait;
}

DslDevice::~DslDevice() = default;

}  // namespace intel_npu::dsl
