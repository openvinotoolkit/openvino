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

#include <string>
#include <filesystem>
#include <map>
#include <memory>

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
    /**
     * @brief Creates a host tensor on top of the memory of the given buffer. The memory is not copied: it is imported
     * into the device context as a host buffer (TensorType::BT_CPU_VA, e.g. OpenCL buffer with CL_MEM_USE_HOST_PTR),
     * so the device accesses the buffer memory directly.
     * The buffer can be an ov::AlignedBuffer or any derived class, e.g. ov::SharedBuffer<T> wrapping memory allocated
     * elsewhere. The returned tensor (UserMemoryHostTensor) stores the buffer, so the memory stays valid while the
     * tensor exists.
     * @note Limitations:
     *  - The buffer data() must be aligned to the device cacheline size and the buffer size() must be a multiple of
     *    the cacheline size (required when CL_MEM_FORCE_HOST_MEMORY_INTEL is used for importing), otherwise an
     *    exception is thrown. Page aligned (4096 bytes) memory and size satisfy this requirement. An ov::SharedBuffer
     *    over arbitrary memory may not satisfy it.
     *  - The buffer memory must not be modified by the user while an inference which uses the tensor is running.
     *  - The imported buffer is not a USM allocation. The zero-copy path in an inference request is used only if the
     *    tensor is created from the same context the model is compiled with, and no element type conversion is
     *    required; otherwise the data is copied. For ov::element::boolean inputs the plugin may try to re-wrap
     *    the memory as USM (which is not supported for regular host memory), so such inputs are not supported.
     *  - The tensor shape cannot be enlarged beyond the shape the tensor was created with.
     *  - ov::element::string tensors are not imported: the buffer memory (which must contain constructed std::string
     *    objects) is only wrapped into a regular host tensor (see ov::IRemoteContext default implementation).
     * @param type Tensor element type.
     * @param shape Tensor shape.
     * @param buffer Buffer with the host memory: ov::AlignedBuffer or a derived class like ov::SharedBuffer<T>.
     * Its size() must not be smaller than the tensor byte size.
     * @return A tensor instance which data() returns buffer->data().
     */
    ov::SoPtr<ov::ITensor> create_host_tensor_from_buffer(ov::element::Type type,
                                                          const ov::Shape& shape,
                                                          const std::shared_ptr<ov::AlignedBuffer>& buffer) override;
    ov::SoPtr<ov::IRemoteTensor> create_tensor(const ov::element::Type& type, const ov::Shape& shape, const ov::AnyMap& params) override;

    cldnn::engine& get_engine();
    const cldnn::engine& get_engine() const;
    const cldnn::device& get_device() { return *m_device; }
    ov::intel_gpu::gpu_handle_param get_external_queue() const { return m_external_queue; }

    cldnn::memory::ptr try_get_cached_memory(size_t hash);
    void add_to_cache(size_t hash, cldnn::memory::ptr memory);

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
