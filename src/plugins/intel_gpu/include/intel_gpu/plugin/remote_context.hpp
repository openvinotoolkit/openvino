// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#ifndef NOMINMAX
# define NOMINMAX
#endif

#include "intel_gpu/runtime/engine_configuration.hpp"
#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/iremote_context.hpp"

#include "intel_gpu/runtime/memory.hpp"
#include "intel_gpu/runtime/engine.hpp"
#include "intel_gpu/runtime/lru_cache.hpp"
#include "intel_gpu/plugin/common_utils.hpp"
#include "openvino/core/weight_sharing_util.hpp"
#include "openvino/runtime/aligned_buffer.hpp"

#include <string>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace cldnn::mp {
class Communicator;
}  // namespace cldnn::mp

namespace ov::intel_gpu {

class RemoteContextImpl : public ov::IRemoteContext {
public:
    using Ptr = std::shared_ptr<RemoteContextImpl>;

    /**
     * @brief Constructs a RemoteContextImpl for internal plugin use.
     *
     * @param device_name Name of the target device.
     * @param devices List of devices associated with the plugin.
     * @param initialize_ctx If true (default), the context is initialized immediately.
     *                       If false, the context is created in an uninitialized state.
     *
     * Used to serve internal plugin needs, such as creating a context for a specific device.
     * Supports optional delayed initialization.
     */
    RemoteContextImpl(const std::string& device_name, std::vector<cldnn::device::ptr> devices, bool initialize_ctx = true);

    /**
     * @brief Constructs a RemoteContextImpl from a user-provided external context or device.
     *
     * @param known_contexts Map of existing in Plugin contexts.
     * @param params Configuration parameters for the remote context. May include:
     *               context, device handles, target device index, tile index, or an external queue handle.
     *
     * Used to serve external context requests, such as when the user provides an existing context.
     * Always creates an initialized context.
     */
    RemoteContextImpl(const std::map<std::string, RemoteContextImpl::Ptr>& known_contexts, const ov::AnyMap& params);

    /**
     * @brief Constructs the context of one rank of a collective group.
     *
     * @param known_contexts Map of existing in Plugin contexts.
     * @param communicator This rank's communicator; the context runs on the communicator's rank device and owns
     *                     the communicator, so every model compiled or imported with the context binds to it.
     */
    RemoteContextImpl(const std::map<std::string, RemoteContextImpl::Ptr>& known_contexts, std::shared_ptr<cldnn::mp::Communicator> communicator);

    /// The MP communicator of this context; null for a context created without MP parameters.
    const std::shared_ptr<cldnn::mp::Communicator>& get_mp_communicator() const { return m_mp_communicator; }

    const std::string& get_device_name() const override;

    const ov::AnyMap& get_property() const override;
    ov::SoPtr<ov::ITensor> create_host_tensor(ov::element::Type type, const ov::Shape& shape) override;
    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type, const ov::Shape& shape, const ov::AnyMap& params) override;

    cldnn::engine& get_engine();
    const cldnn::engine& get_engine() const;
    const cldnn::device& get_device() { return *m_device; }
    ov::intel_gpu::gpu_handle_param get_external_queue() const { return m_external_queue; }

    cldnn::memory::ptr try_get_cached_memory(size_t hash);
    void add_to_cache(size_t hash, cldnn::memory::ptr memory);

    /**
     * @brief Returns the device memory of a constant from a weight-sharing context, created on the first request.
     *
     * Every compiled model of this context gets the same memory for the same constant of the same source buffer.
     * The cache does not keep the memory alive, so it is released together with the last compiled model using it.
     *
     * @param source Source buffer of the constant. A hit needs this very buffer, an equal address is not enough.
     * @param constant_id Id of the constant in the source buffer.
     * @param layout Layout of the constant memory.
     * @param create Allocates and fills the memory on a miss.
     */
    cldnn::memory::ptr get_or_create_shared_constant(const std::shared_ptr<ov::AlignedBuffer>& source,
                                                     ov::weight_sharing::DataID constant_id,
                                                     const cldnn::layout& layout,
                                                     const std::function<cldnn::memory::ptr()>& create);

    /**
     * @brief Initializes the RemoteContext and its associated device.
     *
     * This method performs context initialization if it was deferred during construction
     * (i.e., when the constructor was called with initialize_ctx = false).
     *
     * Has no effect if the context is already initialized.
     */
    void initialize();
    bool is_initialized() const { return m_is_initialized; }

private:
    std::shared_ptr<RemoteContextImpl> get_this_shared_ptr();

    static std::string get_device_name(const std::map<std::string, RemoteContextImpl::Ptr>& known_contexts, cldnn::device::ptr current_device);
    std::shared_ptr<ov::IRemoteTensor> reuse_surface(ov::element::Type type, const ov::Shape& shape, const ov::AnyMap& params);
    std::shared_ptr<ov::IRemoteTensor> reuse_memory(ov::element::Type type, const ov::Shape& shape, cldnn::shared_handle mem, TensorType tensor_type);
    std::shared_ptr<ov::IRemoteTensor> reuse_memory_from_cpu_va(ov::element::Type type,
                                                                const ov::Shape& shape,
                                                                VirtualAddressMemory cpu_va,
                                                                TensorType tensor_type);
    std::shared_ptr<ov::IRemoteTensor> reuse_memory_from_handle(ov::element::Type type,
                                                                const ov::Shape& shape,
                                                                SharedBufferHandle handle,
                                                                TensorType tensor_type);
    std::shared_ptr<ov::IRemoteTensor> reuse_memory_from_file(ov::element::Type type,
                                                              const ov::Shape& shape,
                                                              const std::filesystem::path& file_path,
                                                              size_t offset,
                                                              ov::intel_gpu::AccessMode access);
    std::shared_ptr<ov::IRemoteTensor> create_buffer(ov::element::Type type, const ov::Shape& shape);
    std::shared_ptr<ov::IRemoteTensor> create_usm(ov::element::Type type, const ov::Shape& shape, TensorType alloc_type);
    void check_if_shared() const;

    void init_properties();

    // Declared first so it is destroyed last: the device and the engine below sit on the
    // device-group context the communicator keeps alive.
    std::shared_ptr<cldnn::mp::Communicator> m_mp_communicator;
    std::shared_ptr<cldnn::device> m_device;
    std::shared_ptr<cldnn::engine> m_engine;
    ov::intel_gpu::gpu_handle_param m_va_display = nullptr;
    ov::intel_gpu::gpu_handle_param m_external_queue = nullptr;


    ContextType m_type;
    std::string m_device_name;
    static const size_t cache_capacity = 100;
    cldnn::LruCache<size_t, std::weak_ptr<cldnn::memory>> m_memory_cache =
        cldnn::LruCache<size_t, std::weak_ptr<cldnn::memory>>(cache_capacity);
    std::mutex m_cache_mutex;

    struct SharedConstantKey {
        const ov::AlignedBuffer* source;
        ov::weight_sharing::DataID constant_id;
        cldnn::layout layout;
        bool operator==(const SharedConstantKey& other) const {
            return source == other.source && constant_id == other.constant_id && layout == other.layout;
        }
    };
    struct SharedConstantKeyHash {
        size_t operator()(const SharedConstantKey& key) const;
    };
    struct SharedConstant {
        std::weak_ptr<ov::AlignedBuffer> source;
        std::weak_ptr<cldnn::memory> memory;
    };
    // Unbounded unlike m_memory_cache: an evicted constant would silently get a second device copy
    std::unordered_map<SharedConstantKey, SharedConstant, SharedConstantKeyHash> m_shared_constants;
    std::mutex m_shared_constants_mutex;

    bool m_is_initialized = false;
    std::once_flag m_initialize_flag;

    ov::AnyMap properties;
};

inline RemoteContextImpl::Ptr get_context_impl(ov::SoPtr<ov::IRemoteContext> ptr) {
    auto casted = std::dynamic_pointer_cast<RemoteContextImpl>(ptr._ptr);
    OPENVINO_ASSERT(casted, "[GPU] Invalid remote context type. Can't cast to ov::intel_gpu::RemoteContext type");
    return casted;
}

}  // namespace ov::intel_gpu
