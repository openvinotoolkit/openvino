// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "openvino/runtime/intel_gpu/remote_properties.hpp"
#include "openvino/runtime/make_tensor.hpp"
#include "openvino/runtime/tensor.hpp"
#include "openvino/core/memory_util.hpp"
#include "openvino/util/mmap_object.hpp"
#include "intel_gpu/plugin/remote_context.hpp"
#include "intel_gpu/plugin/remote_tensor.hpp"
#include "intel_gpu/plugin/usm_host_tensor.hpp"
#include "intel_gpu/runtime/itt.hpp"
#include "intel_gpu/runtime/device_query.hpp"
#include "intel_gpu/runtime/utils.hpp"
#ifdef OV_GPU_WITH_ZE_RT
#    include "ze/ze_device.hpp"
#endif
#include <memory>

namespace ov::intel_gpu {

namespace {

template <typename Type>
Type extract_object(const ov::AnyMap& params, const ov::Property<Type>& p) {
    auto itrHandle = params.find(p.name());
    OPENVINO_ASSERT(itrHandle != params.end(), "[GPU] No parameter ", p.name(), " found in parameters map");
    ov::Any res = itrHandle->second;
    return res.as<Type>();
}


ov::MmapMode to_util_mmap_mode(ov::intel_gpu::AccessMode access) {
    switch (access) {
    case ov::intel_gpu::AccessMode::READ:
        return ov::MmapMode::READ;
    case ov::intel_gpu::AccessMode::READ_WRITE:
        return ov::MmapMode::READ_WRITE;
    }
    OPENVINO_THROW("[GPU] Unsupported file access mode");
}

ContextType get_default_context_type() {
    #ifdef OV_GPU_WITH_ZE_RT
        return ContextType::ZE;
    #elif defined(OV_GPU_WITH_OCL_RT)
        return ContextType::OCL;
    #elif defined(OV_GPU_WITH_SYCL_RT)
        return ContextType::SYCL;
    #else
        #error "Expected OpenVINO GPU runtime macros to be defined"
    #endif
}

}  // namespace

RemoteContextImpl::RemoteContextImpl(const std::string& device_name, std::vector<cldnn::device::ptr> devices, bool initialize_ctx)
    : m_device_name(device_name) {
    OPENVINO_ASSERT(devices.size() == 1, "[GPU] Currently context can be created for single device only");
    m_device = devices.front();
    m_type = get_default_context_type();
    const auto &info = m_device->get_info();
    if (m_type == ContextType::ZE && info.supports_leo) {
        m_type = ContextType::OCL;
        GPU_DEBUG_INFO << "Enabled Level Zero - OpenCL interoperability for "
            << m_device_name << " (" << info.dev_name << ")" << std::endl;
    }

    if (initialize_ctx) {
        initialize();
    }
}

RemoteContextImpl::RemoteContextImpl(const std::map<std::string, RemoteContextImpl::Ptr>& known_contexts, const AnyMap& params) {
    gpu_handle_param context_id = nullptr;
    int ctx_device_id = 0;
    int target_tile_id = -1;
    m_type = get_default_context_type();

#ifdef OV_GPU_WITH_ZE_RT
    // Fast path for an externally-managed L0 context shared across multiple
    // engines (e.g. tensor-parallel ranks). The caller supplies the L0
    // (driver, device, context) triple directly and retains ownership of the
    // context. This bypasses device_query because L0 has no API to enumerate
    // devices belonging to a context.
    if (params.find(ov::intel_gpu::context_type.name()) != params.end() &&
        extract_object(params, ov::intel_gpu::context_type) == ov::intel_gpu::ContextType::ZE &&
        params.find(ov::intel_gpu::ze_context.name()) != params.end()) {
        auto ze_ctx_h = extract_object(params, ov::intel_gpu::ze_context);
        OPENVINO_ASSERT(ze_ctx_h != nullptr,
                        "[GPU] Shared ZE context handle must not be null");
        OPENVINO_ASSERT(params.find(ov::intel_gpu::ze_device_handle.name()) != params.end(),
                        "[GPU] Shared ZE context requires ", ov::intel_gpu::ze_device_handle.name());
        OPENVINO_ASSERT(params.find(ov::intel_gpu::ze_driver_handle.name()) != params.end(),
                        "[GPU] Shared ZE context requires ", ov::intel_gpu::ze_driver_handle.name());

        auto ze_dev_h    = extract_object(params, ov::intel_gpu::ze_device_handle);
        auto ze_driver_h = extract_object(params, ov::intel_gpu::ze_driver_handle);

        // Wrap the caller-supplied handles as borrowed resources so ze_device
        // does NOT call zeContextDestroy in its RAII teardown — the ze_context
        // is owned by the caller (e.g. TENSOR_PARALLEL's shared multi-device
        // context on TPL0SharedContext) and must outlive this rank device.
        // `initialize_device=false` also skips the internal zeContextCreate
        // that would otherwise fire when the passed ze_context_resource is
        // non-empty (ze_device::initialize is a no-op in that case, but we
        // pass false anyway to make the intent explicit).
        m_device = std::make_shared<cldnn::ze::ze_device>(
            cldnn::ze::ze_driver_resource(reinterpret_cast<ze_driver_handle_t>(ze_driver_h),
                                          /*is_borrowed=*/true),
            cldnn::ze::ze_device_resource(reinterpret_cast<ze_device_handle_t>(ze_dev_h),
                                          /*is_borrowed=*/true),
            cldnn::ze::ze_context_resource(reinterpret_cast<ze_context_handle_t>(ze_ctx_h),
                                           /*is_borrowed=*/true),
            /*initialize_device=*/false);
        m_type = ContextType::ZE;
        m_device_name = get_device_name(known_contexts, m_device);

        initialize();
        return;
    }
#endif  // OV_GPU_WITH_ZE_RT

    if (!params.empty()) {
        auto ctx_type = extract_object(params, ov::intel_gpu::context_type);
#ifdef OV_GPU_WITH_SYCL_RT
        // The SYCL engine can only run on a SYCL context, so OpenCL, VA and Level Zero handles can't be shared with it.
        OPENVINO_ASSERT(ctx_type == ov::intel_gpu::ContextType::SYCL,
                        "[GPU] Only ContextType::SYCL can be shared with the SYCL runtime, but ", ctx_type, " is specified");
#else
        OPENVINO_ASSERT(ctx_type != ov::intel_gpu::ContextType::SYCL, "[GPU] ContextType::SYCL can be shared only with the SYCL runtime");
#endif

        if (ctx_type == ov::intel_gpu::ContextType::OCL || ctx_type == ov::intel_gpu::ContextType::SYCL) {
            // For the SYCL context type ocl_context holds a sycl::context* and ocl_queue a sycl::queue*.
            context_id = extract_object(params, ov::intel_gpu::ocl_context);
            OPENVINO_ASSERT(context_id != nullptr, "[GPU] Can't create shared ", ctx_type, " context as user handle is nullptr! Params:\n", params);

            if (params.find(ov::intel_gpu::ocl_queue.name()) != params.end()) {
                m_external_queue = extract_object(params, ov::intel_gpu::ocl_queue);
            }

            if (params.find(ov::intel_gpu::ocl_context_device_id.name()) != params.end()) {
                ctx_device_id = extract_object(params, ov::intel_gpu::ocl_context_device_id);
            }
        } else if (ctx_type == ov::intel_gpu::ContextType::VA_SHARED) {
            m_va_display = extract_object(params, ov::intel_gpu::va_device);
            OPENVINO_ASSERT(m_va_display != nullptr, "[GPU] Can't create shared VA/DX context as user handle is nullptr! Params:\n", params);
        } else if (ctx_type == ov::intel_gpu::ContextType::ZE) {
            OPENVINO_THROW("Level Zero interoperability is not supported");
        } else {
            OPENVINO_THROW("Invalid execution context type", ctx_type);
        }
        m_type = ctx_type;
        if (params.find(ov::intel_gpu::tile_id.name()) != params.end()) {
            target_tile_id = extract_object(params, ov::intel_gpu::tile_id);
        }
    }

    const auto initialize_devices = true;

#ifdef OV_GPU_WITH_SYCL_RT
    // The SYCL device detector returns no sub-devices for a user context, so a tile of the user context can't be selected.
    OPENVINO_ASSERT(target_tile_id == -1, "[GPU] tile_id is not supported for a shared context with the SYCL runtime");
    cldnn::device_query query(cldnn::engine_types::sycl, cldnn::runtime_types::sycl, context_id, nullptr, ctx_device_id, target_tile_id, initialize_devices);
#else
    // Always use OCL for device query
    // Query will return devices compatible with default runtime
    cldnn::device_query query(cldnn::engine_types::ocl, cldnn::runtime_types::ocl, context_id, m_va_display, ctx_device_id, target_tile_id, initialize_devices);
#endif
    auto device_map = query.get_available_devices();
    OPENVINO_ASSERT(device_map.size() == 1, "[GPU] Exactly one device expected in case of context sharing, but ", device_map.size(), " found");

    m_device = device_map.begin()->second;
    m_device_name = get_device_name(known_contexts, m_device);

    initialize();
}

cldnn::engine& RemoteContextImpl::get_engine() {
    OPENVINO_ASSERT(m_is_initialized, "[GPU] Can't obtain engine from uninitialized RemoteContext. Please initialize the context first");
    return *m_engine;
}

const cldnn::engine& RemoteContextImpl::get_engine() const {
    OPENVINO_ASSERT(m_is_initialized, "[GPU] Can't obtain engine from uninitialized RemoteContext. Please initialize the context first");
    return *m_engine;
}

void RemoteContextImpl::init_properties() {
    switch (m_type) {
    case ContextType::OCL:
        properties.insert(ov::intel_gpu::context_type(ov::intel_gpu::ContextType::OCL));
        properties.insert(ov::intel_gpu::ocl_context(m_engine->get_user_context(cldnn::runtime_types::ocl)));
        properties.insert(ov::intel_gpu::ocl_queue(m_external_queue));
        break;
    case ContextType::VA_SHARED:
        properties.insert(ov::intel_gpu::context_type(ov::intel_gpu::ContextType::VA_SHARED));
        properties.insert(ov::intel_gpu::ocl_context(m_engine->get_user_context(cldnn::runtime_types::ocl)));
        properties.insert(ov::intel_gpu::va_device(m_va_display));
        break;
    case ContextType::ZE:
        properties.insert(ov::intel_gpu::context_type(ov::intel_gpu::ContextType::ZE));
        properties.insert(ov::intel_gpu::ocl_context(m_engine->get_user_context(cldnn::runtime_types::ze)));
#ifdef OV_GPU_WITH_ZE_RT
        // TENSOR_PARALLEL plugin (and any external caller wiring up their own
        // ze_context) reads these explicit ZE handles from the property map
        // when re-creating a rank-scoped remote context.  Master's refactor
        // routes the same ze context through the `ocl_context` key for the
        // generic runtime-agnostic path; the block below preserves the
        // typed keys for the ZE-specific consumers.
        if (auto ze_dev = std::dynamic_pointer_cast<cldnn::ze::ze_device>(m_device)) {
            properties.insert(ov::intel_gpu::ze_context(static_cast<gpu_handle_param>(ze_dev->get_context().handle())));
            properties.insert(ov::intel_gpu::ze_device_handle(static_cast<gpu_handle_param>(ze_dev->get_device().handle())));
            properties.insert(ov::intel_gpu::ze_driver_handle(static_cast<gpu_handle_param>(ze_dev->get_driver().handle())));
        }
#endif
        break;
    case ContextType::SYCL:
        properties.insert(ov::intel_gpu::context_type(ov::intel_gpu::ContextType::SYCL));
        // ocl_context holds a pointer to the sycl::context that every allocation and command queue of the engine belongs to.
        // It is the context created by the plugin, or the copy of the user context for a shared RemoteContext.
        properties.insert(ov::intel_gpu::ocl_context(m_engine->get_user_context(cldnn::runtime_types::sycl)));
        properties.insert(ov::intel_gpu::ocl_queue(m_external_queue));
        break;
    default:
        OPENVINO_THROW("[GPU] Unsupported shared context type ", m_type);
    }
}

const ov::AnyMap& RemoteContextImpl::get_property() const {
    OPENVINO_ASSERT(m_is_initialized, "[GPU] get_property() called on uninitialized context. Please initialize the context before use");
    return properties;
}

std::shared_ptr<RemoteContextImpl> RemoteContextImpl::get_this_shared_ptr() {
    return std::static_pointer_cast<RemoteContextImpl>(shared_from_this());
}

ov::SoPtr<ov::ITensor> RemoteContextImpl::create_host_tensor(const ov::element::Type type, const ov::Shape& shape) {
    OPENVINO_ASSERT(m_is_initialized, "[GPU] create_host_tensor() called on uninitialized context. Please initialize the context before use");
    if (type != ov::element::string && m_engine->use_unified_shared_memory()) {
        return { std::make_shared<USMHostTensor>(get_this_shared_ptr(), type, shape), nullptr };
    }
    return {ov::make_tensor(type, shape), nullptr};
}

ov::SoPtr<ov::IRemoteTensor> RemoteContextImpl::create_tensor(const ov::element::Type& type, const ov::Shape& shape, const ov::AnyMap& params) {
    OPENVINO_ASSERT(m_is_initialized, "[GPU] create_tensor() called on uninitialized context. Please initialize the context before use");

    if (params.empty()) {
        // user wants plugin to allocate tensor by itself and return handle
        return { create_buffer(type, shape), nullptr };
    }  // user will supply shared object handle
        auto mem_type = extract_object(params, ov::intel_gpu::shared_mem_type);

        bool is_usm = mem_type == ov::intel_gpu::SharedMemType::USM_HOST_BUFFER ||
                      mem_type == ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER ||
                      mem_type == ov::intel_gpu::SharedMemType::USM_USER_BUFFER;

#ifdef OV_GPU_WITH_SYCL_RT
        // Only USM and SYCL buffers can be shared on the SYCL runtime. The other types are rejected here, before any
        // handle is used or any file is mapped. OCL_BUFFER in particular must not reach the SYCL engine, which takes a
        // shared buffer handle as a sycl::buffer*.
        if (!is_usm && mem_type != ov::intel_gpu::SharedMemType::SYCL_BUFFER) {
            OPENVINO_THROW("[GPU] Shared memory type ",
                           mem_type,
                           " is not supported on the SYCL runtime. Supported types are USM_USER_BUFFER, "
                           "USM_HOST_BUFFER, USM_DEVICE_BUFFER and SYCL_BUFFER");
        }
#endif

        OPENVINO_ASSERT(!is_usm || m_engine->use_unified_shared_memory(),
                        "[GPU] Can't create USM tensor as USM is not supported (or manually disabled) on current device");

        if (ov::intel_gpu::SharedMemType::VA_SURFACE == mem_type) {
            check_if_shared();
            return { reuse_surface(type, shape, params), nullptr };
        }
        if (ov::intel_gpu::SharedMemType::USM_HOST_BUFFER == mem_type) {
            return { create_usm(type, shape, TensorType::BT_USM_HOST_INTERNAL), nullptr };
        }
        if (ov::intel_gpu::SharedMemType::USM_DEVICE_BUFFER == mem_type) {
            return { create_usm(type, shape, TensorType::BT_USM_DEVICE_INTERNAL), nullptr };
        }

        TensorType tensor_type;
        cldnn::shared_handle mem = nullptr;

        if (ov::intel_gpu::SharedMemType::OCL_BUFFER == mem_type) {
            tensor_type = TensorType::BT_BUF_SHARED;
            mem = extract_object(params, ov::intel_gpu::mem_handle);
        } else if (ov::intel_gpu::SharedMemType::USM_USER_BUFFER == mem_type) {
            tensor_type = TensorType::BT_USM_SHARED;
            mem = extract_object(params, ov::intel_gpu::mem_handle);
        } else if (ov::intel_gpu::SharedMemType::SYCL_BUFFER == mem_type) {
#ifdef OV_GPU_WITH_SYCL_RT
            // mem_handle holds a sycl::buffer<std::byte, 1>*, which the SYCL engine shares like a buffer handle.
            tensor_type = TensorType::BT_BUF_SHARED;
            mem = extract_object(params, ov::intel_gpu::mem_handle);
#else
            // Other runtimes would take the handle for their own buffer type, so a SYCL buffer must not reach them.
            OPENVINO_THROW("[GPU] SYCL_BUFFER can be shared only with the SYCL runtime");
#endif
        } else if (ov::intel_gpu::SharedMemType::CPU_VA == mem_type) {
            tensor_type = TensorType::BT_CPU_VA;
            mem = extract_object(params, ov::intel_gpu::cpu_va);
            auto size = extract_object(params, ov::intel_gpu::cpu_va_size);
            // cpu_va_access is optional for backward compatibility with callers that build params manually
            auto access = ov::intel_gpu::AccessMode::READ_WRITE;
            if (auto it = params.find(ov::intel_gpu::cpu_va_access.name()); it != params.end()) {
                access = it->second.as<ov::intel_gpu::AccessMode>();
            }
            return { reuse_memory_from_cpu_va(type, shape, VirtualAddressMemory{mem, size, access}, tensor_type), nullptr };
        } else if (ov::intel_gpu::SharedMemType::MMAPED_FILE == mem_type) {
            const auto fd = extract_object(params, ov::intel_gpu::file_descriptor);
            return { reuse_memory_from_file(type, shape, fd.path, fd.offset, fd.access), nullptr };
        } else if (ov::intel_gpu::SharedMemType::OCL_IMAGE2D == mem_type) {
            tensor_type = TensorType::BT_IMG_SHARED;
            mem = extract_object(params, ov::intel_gpu::mem_handle);
#ifdef _WIN32
        } else if (ov::intel_gpu::SharedMemType::DX_BUFFER == mem_type) {
            tensor_type = TensorType::BT_DX_BUF_SHARED;
            mem = extract_object(params, ov::intel_gpu::dev_object_handle);
            check_if_shared();
#endif
        } else if (ov::intel_gpu::SharedMemType::BUFFER_FROM_HANDLE == mem_type) {
            tensor_type = TensorType::BT_BUF_SHARED_FROM_HANDLE;
            const auto os_handle = extract_object(params, ov::intel_gpu::os_handle);
            SharedBufferHandle handle{os_handle};
            return { reuse_memory_from_handle(type, shape, handle, tensor_type), nullptr };
        } else {
            OPENVINO_THROW("[GPU] Unsupported shared object type ", mem_type);
        }

        return { reuse_memory(type, shape, mem, tensor_type), nullptr };
}

// For external contexts we try to match underlying handles with default contexts created by plugin to find device name
std::string RemoteContextImpl::get_device_name(const std::map<std::string, RemoteContextImpl::Ptr>& known_contexts, const cldnn::device::ptr current_device) {
    std::string device_name = "GPU";
    for (const auto& c : known_contexts) {
        if (c.second->m_device->is_same(current_device)) {
            device_name = c.second->get_device_name();
            break;
        }
    }
    return device_name;
}

const std::string& RemoteContextImpl::get_device_name() const {
    return m_device_name;
}

cldnn::memory::ptr RemoteContextImpl::try_get_cached_memory(size_t hash) {
    std::lock_guard<std::mutex> lock(m_cache_mutex);
    if (!m_memory_cache.has(hash)) {
        return nullptr;
    }

    auto cached_memory = m_memory_cache.get(hash);
    if (auto memory = cached_memory.lock()) {
        return memory;
    }

    // The last tensor which wrapped that memory is gone, so the entry is erased instead of being kept as the most recently used one
    m_memory_cache.erase(hash);
    return nullptr;
}

void RemoteContextImpl::add_to_cache(size_t hash, cldnn::memory::ptr memory) {
    std::lock_guard<std::mutex> lock(m_cache_mutex);
    m_memory_cache.add(hash, memory);
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::reuse_surface(const ov::element::Type type, const ov::Shape& shape, const ov::AnyMap& params) {
    uint32_t plane = extract_object(params, ov::intel_gpu::va_plane);

#ifdef _WIN32
    cldnn::shared_handle surf = extract_object(params, ov::intel_gpu::dev_object_handle);
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, TensorType::BT_SURF_SHARED, surf, 0, plane);
#else
    cldnn::shared_surface surf = extract_object(params, ov::intel_gpu::dev_object_handle);
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, TensorType::BT_SURF_SHARED, nullptr, surf, plane);
#endif
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::reuse_memory(const ov::element::Type type,
                                                                   const ov::Shape& shape,
                                                                   cldnn::shared_handle mem,
                                                                   TensorType tensor_type) {
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, tensor_type, mem);
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::reuse_memory_from_cpu_va(const ov::element::Type type,
                                                                   const ov::Shape& shape,
                                                                   VirtualAddressMemory cpu_va,
                                                                   TensorType tensor_type) {
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, tensor_type, nullptr, 0, 0, ov::intel_gpu::SharedBufferHandle{}, cpu_va);
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::reuse_memory_from_handle(const ov::element::Type type,
                                                                   const ov::Shape& shape,
                                                                   ov::intel_gpu::SharedBufferHandle handle,
                                                                   TensorType tensor_type) {
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, tensor_type, nullptr, 0, 0, handle);
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::reuse_memory_from_file(const ov::element::Type type,
                                                                   const ov::Shape& shape,
                                                                   const std::filesystem::path& file_path,
                                                                   size_t offset,
                                                                   ov::intel_gpu::AccessMode access) {
    const auto byte_size = ov::util::get_memory_size_safe(type, shape);
    OPENVINO_ASSERT(byte_size, "[GPU] Cannot calculate memory size for element type ", type, " and shape ", shape);

    const auto alignment = ov::util::get_system_alloc_granularity();
    OPENVINO_ASSERT(alignment != 0 && offset % alignment == 0,
                    "[GPU] Offset ",
                    offset,
                    " must be a multiple of ",
                    alignment);
    // Memory-map the file. The mapping is retained inside the RemoteTensorImpl so it stays
    // alive for the whole tensor lifetime (GPU wraps the host pointer via CL_MEM_USE_HOST_PTR).
    auto mapped_memory = ov::load_mmap_object(file_path, offset, *byte_size, to_util_mmap_mode(access));

    auto import_size = *byte_size;
    const auto cacheline_size = static_cast<size_t>(get_engine().get_device_info().cacheline_size.value_or(0));
    if (cacheline_size > 0 && alignment % cacheline_size == 0) {
        import_size = cldnn::align_to(import_size, cacheline_size);
    }

    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(),
                                              shape,
                                              type,
                                              TensorType::BT_CPU_VA,
                                              nullptr,
                                              0,
                                              0,
                                              ov::intel_gpu::SharedBufferHandle{},
                                              VirtualAddressMemory{mapped_memory->data(), static_cast<int64_t>(import_size), access},
                                              mapped_memory);
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::create_buffer(const ov::element::Type type, const ov::Shape& shape) {
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, TensorType::BT_BUF_INTERNAL);
}

std::shared_ptr<ov::IRemoteTensor> RemoteContextImpl::create_usm(const ov::element::Type type, const ov::Shape& shape, TensorType alloc_type) {
    return std::make_shared<RemoteTensorImpl>(get_this_shared_ptr(), shape, type, alloc_type);
}

void RemoteContextImpl::check_if_shared() const {
    OPENVINO_ASSERT(m_type == ContextType::VA_SHARED, "[GPU] Shared context is required to to share this type of memory");
}

void RemoteContextImpl::initialize() {
    std::call_once(m_initialize_flag, [this]() {
        GPU_DEBUG_INFO << "Initialize RemoteContext for " << m_device_name << " (" << m_device->get_info().dev_name << ")" << std::endl;

        m_device->initialize();  // Initialize associated device before use
        m_engine = cldnn::engine::create(
            cldnn::get_default_engine_type(), cldnn::get_default_runtime_type(), m_device);

        init_properties();

        m_is_initialized = true;
});
}

}  // namespace ov::intel_gpu
