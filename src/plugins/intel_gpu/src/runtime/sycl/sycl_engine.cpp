// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Copyright (C) 2026 FUJITSU LIMITED
//

#include "sycl_engine.hpp"
#include "intel_gpu/runtime/utils.hpp"
#include "sycl_kernel.hpp"
#include "sycl_common.hpp"
#include "sycl_memory.hpp"
#include "sycl_stream.hpp"
#include "sycl_engine_factory.hpp"
#ifdef OV_GPU_VENDOR_INTEL
#include "intel/sycl_kernel_builder.hpp"
#endif
#ifdef OV_GPU_VENDOR_NVIDIA
#include "nvidia/sycl_kernel_builder.hpp"
#endif
#include <string>
#include <vector>
#include <memory>
#include <set>
#include <stdexcept>

// NOTE: Due to buggy scope transition of warnings we need to disable warning in place of use/instantation
//       of some types (even though we already disabled them in scope of definition of these types).
//       Moreover this warning is pretty much now only for annoyance: it is generated due to lack
//       of proper support for mangling of custom GCC attributes into type name (usually when used
//       with templates, even from standard library).
#if defined __GNUC__ && __GNUC__ >= 6
#pragma GCC diagnostic ignored "-Wignored-attributes"
#endif

#ifdef ENABLE_ONEDNN_FOR_GPU
#include <oneapi/dnnl/dnnl_sycl.hpp>
#include "intel_gpu/runtime/file_util.hpp"
#endif

namespace cldnn {
namespace sycl {

sycl_engine::sycl_engine(const device::ptr dev, runtime_types runtime_type)
    : engine(dev) {
    OPENVINO_ASSERT(runtime_type == runtime_types::sycl, "[GPU] Invalid runtime type specified for SYCL engine. Only SYCL runtime is supported");

    _service_stream = std::make_unique<sycl_stream>(*this, ExecutionConfig());
}

backend_types sycl_engine::backend_type() const {
    auto backend = get_sycl_device().get_backend();
    switch (backend) {
        case ::sycl::backend::opencl: return backend_types::ocl;
        case ::sycl::backend::ext_oneapi_hip: return backend_types::hip;
        case ::sycl::backend::ext_oneapi_cuda: return backend_types::cuda;
        case ::sycl::backend::ext_oneapi_level_zero: return backend_types::ze;
        default:
            OPENVINO_THROW("[GPU] Unsupported SYCL backend type: ", backend);
    }
}

#ifdef ENABLE_ONEDNN_FOR_GPU
void sycl_engine::create_onednn_engine(const ExecutionConfig& config) {
    const std::lock_guard<std::mutex> lock(onednn_mutex);
#if defined(OV_GPU_VENDOR_INTEL)
    OPENVINO_ASSERT(_device->get_info().vendor_id == INTEL_VENDOR_ID, "[GPU] OneDNN engine can be used for Intel GPUs only");
#elif defined(OV_GPU_VENDOR_NVIDIA)
    OPENVINO_ASSERT(_device->get_info().vendor_id == NVIDIA_VENDOR_ID, "[GPU] OneDNN engine can be used for NVIDIA GPUs only");
#endif
    if (!_onednn_engine) {
        auto casted = std::dynamic_pointer_cast<sycl_device>(_device);
        OPENVINO_ASSERT(casted, "[GPU] Invalid device type stored in sycl_engine");

        _onednn_engine = std::make_shared<dnnl::engine>(dnnl::sycl_interop::make_engine(casted->get_device(), casted->get_context()));
    }
}

#endif

const ::sycl::context& sycl_engine::get_sycl_context() const {
    auto sycl_device = std::dynamic_pointer_cast<sycl::sycl_device>(_device);
    OPENVINO_ASSERT(sycl_device, "[GPU] Invalid device type for sycl_engine");
    return sycl_device->get_context();
}

const ::sycl::device& sycl_engine::get_sycl_device() const {
    auto sycl_device = std::dynamic_pointer_cast<sycl::sycl_device>(_device);
    OPENVINO_ASSERT(sycl_device, "[GPU] Invalid device type for sycl_engine");
    return sycl_device->get_device();
}

allocation_type sycl_engine::detect_usm_allocation_type(const void* memory) const {
    if (use_unified_shared_memory()) {
        return sycl::gpu_usm::detect_allocation_type(this, memory);
    } else {
        return allocation_type::unknown;
    }
}

memory::ptr sycl_engine::import_buffer(const layout& layout, ov::intel_gpu::os_handle_param external_handle) {
    OPENVINO_NOT_IMPLEMENTED;
}

memory::ptr sycl_engine::allocate_memory(const layout& layout, allocation_type type, bool reset) {
    OPENVINO_ASSERT(!layout.is_dynamic() || layout.has_upper_bound(), "[GPU] Can't allocate memory for dynamic layout");

    check_allocatable(layout, type);

    try {
        memory::ptr res = nullptr;
        if (layout.format.is_image_2d()) {
            OPENVINO_NOT_IMPLEMENTED;
            //res = std::make_shared<sycl::gpu_image2d>(this, layout);
        } else if (type == allocation_type::sycl_buffer) {
            res = std::make_shared<sycl::gpu_buffer>(this, layout);
        } else if (type == allocation_type::cl_mem) {
            OPENVINO_THROW("[GPU] SYCL engine does not support allocation_type::cl_mem");
        } else {
            res = std::make_shared<sycl::gpu_usm>(this, layout, type);
        }

        if (reset || res->is_memory_reset_needed(layout)) {
            auto ev = res->fill(get_service_stream());
            if (ev) {
                get_service_stream().wait_for_events({ev});
            }
        }

        return res;
    } catch (const ::sycl::exception& e) {
        OPENVINO_THROW("[GPU] SYCL memory allocation failed: ", e.what());
    }
}

memory::ptr sycl_engine::create_subbuffer(const memory& memory, const layout& new_layout, size_t byte_offset) {
    OPENVINO_ASSERT(memory.get_engine() == this, "[GPU] trying to create a subbuffer from a buffer allocated by a different engine");
    try {
        if (new_layout.format.is_image_2d()) {
            OPENVINO_NOT_IMPLEMENTED;
        } else if (memory_capabilities::is_usm_type(memory.get_allocation_type())) {
            const auto requested_mem_size = new_layout.bytes_count();
            const auto parent_mem_size = memory.size();
            OPENVINO_ASSERT(byte_offset <= parent_mem_size && byte_offset + requested_mem_size <= parent_mem_size,
                            "[GPU] Sub-buffer size (", requested_mem_size,
                            ") + offset (", byte_offset,
                            ") exceeds parent buffer size (", parent_mem_size, ")");

            auto& new_buf = downcast<const sycl::gpu_usm>(memory);
            auto sub_buffer = sycl::UsmMemory(new_buf.get_buffer(), requested_mem_size, byte_offset);

            return std::make_shared<sycl::gpu_usm>(this,
                                                   new_layout,
                                                   sub_buffer,
                                                   memory.get_allocation_type(),
                                                   memory.get_mem_tracker());
        } else {
            return downcast<const sycl::gpu_buffer>(memory).create_subbuffer(new_layout, byte_offset);
        }
    } catch (const ::sycl::exception& e) {
        OPENVINO_THROW("[GPU] SYCL subbuffer creation failed: ", e.what());
    }
}

memory_ptr sycl_engine::create_hostbuffer(void* cpu_address, size_t data_size, allocation_type _allocation_type, const layout output_layout) {
    OPENVINO_NOT_IMPLEMENTED;
}

memory_ptr sycl_engine::create_hostbuffer(const void* cpu_address, size_t data_size, allocation_type _allocation_type, const layout output_layout, bool host_read_only) {
    OPENVINO_NOT_IMPLEMENTED;
}

memory::ptr sycl_engine::reinterpret_buffer(const memory& memory, const layout& new_layout) {
    OPENVINO_ASSERT(memory.get_engine() == this, "[GPU] trying to reinterpret buffer allocated by a different engine");
    OPENVINO_ASSERT(new_layout.format.is_image() == memory.get_layout().format.is_image(),
                    "[GPU] trying to reinterpret between image and non-image layouts. Current: ",
                    memory.get_layout().format.to_string(), " Target: ", new_layout.format.to_string());

    try {
        if (new_layout.format.is_image_2d()) {
            OPENVINO_NOT_IMPLEMENTED;
        } else if (memory_capabilities::is_usm_type(memory.get_allocation_type())) {
            // Use the USM view size, not memory.size(): a shrunk memory may be expanded back to it,
            // but a sub-buffer must not grow into its siblings' region.
            const auto& buffer = downcast<const sycl::gpu_usm>(memory).get_buffer();
            const auto requested_mem_size = new_layout.bytes_count();
            const auto buffer_size = buffer.size();
            OPENVINO_ASSERT(requested_mem_size <= buffer_size,
                            "[GPU] Reinterpret buffer size (", requested_mem_size,
                            ") exceeds underlying buffer size (", buffer_size, ")");

            return std::make_shared<sycl::gpu_usm>(this,
                                                   new_layout,
                                                   buffer,
                                                   memory.get_allocation_type(),
                                                   memory.get_mem_tracker());
        } else {
            return downcast<const sycl::gpu_buffer>(memory).reinterpret(new_layout);
        }
    } catch (const ::sycl::exception& e) {
        OPENVINO_THROW("[GPU] SYCL buffer reinterpretation failed: ", e.what());
    }
}

memory::ptr sycl_engine::reinterpret_handle(const layout& new_layout, shared_mem_params params) {
    try {
        if (new_layout.format.is_image_2d() && params.mem_type == shared_mem_type::shared_mem_image) {
            OPENVINO_NOT_IMPLEMENTED;
        } else if (new_layout.format.is_image_2d() && params.mem_type == shared_mem_type::shared_mem_vasurface) {
            OPENVINO_THROW("[GPU] SYCL runtime does not support shared_mem_vasurface for image_2d");
#ifdef _WIN32
        } else if (params.mem_type == shared_mem_type::shared_mem_dxbuffer) {
            OPENVINO_THROW("[GPU] SYCL runtime does not support shared_mem_dxbuffer");
#endif
        } else if (params.mem_type == shared_mem_type::shared_mem_buffer) {
            // For the SYCL runtime a shared buffer handle is a pointer to a ::sycl::buffer<std::byte, 1>. The memory
            // object keeps its own copy of the buffer, which refers to the same storage as the user's one.
            const auto* user_buffer = static_cast<const ::sycl::buffer<std::byte, 1>*>(params.mem);
            OPENVINO_ASSERT(user_buffer != nullptr, "[GPU] Can't share a SYCL buffer as the user handle is nullptr");
            OPENVINO_ASSERT(user_buffer->byte_size() >= new_layout.bytes_count(),
                            "[GPU] The shared SYCL buffer is too small: ",
                            user_buffer->byte_size(),
                            " bytes are given, but ",
                            new_layout.bytes_count(),
                            " bytes are required");
            return std::make_shared<sycl::gpu_buffer>(this, new_layout, *user_buffer, nullptr);
        } else if (params.mem_type == shared_mem_type::shared_mem_usm) {
            auto alloc_type = gpu_usm::detect_allocation_type(this, params.mem);
            OPENVINO_ASSERT(memory_capabilities::is_usm_type(alloc_type),
                            "[GPU] Provided USM pointer is not a valid USM allocation in the current SYCL context");

            // NOTE: Unlike OCL/ZE backends, SYCL standard does not provide an API to query
            // the actual allocation size of an external USM pointer, so we trust the layout size.
            // The caller is responsible for ensuring the USM allocation is at least as large as layout.bytes_count().
            auto requested_mem_size = new_layout.bytes_count();
            sycl::UsmMemory usm_buffer(get_sycl_context(), get_sycl_device(), params.mem, requested_mem_size);

            return std::make_shared<sycl::gpu_usm>(this, new_layout, usm_buffer, alloc_type, nullptr);
        } else {
            OPENVINO_THROW("[GPU] unknown shared object format or type");
        }
    } catch (const ::sycl::exception& e) {
        OPENVINO_THROW("[GPU] SYCL handle reinterpretation failed: ", e.what());
    }
}

bool sycl_engine::is_the_same_buffer(const memory& mem1, const memory& mem2) const {
    if (mem1.get_engine() != this || mem2.get_engine() != this)
        return false;
    if (mem1.get_allocation_type() != mem2.get_allocation_type())
        return false;
    if (&mem1 == &mem2)
        return true;

    if (!memory_capabilities::is_usm_type(mem1.get_allocation_type())) {
        return downcast<const sycl::gpu_buffer>(mem1).get_buffer() ==
               downcast<const sycl::gpu_buffer>(mem2).get_buffer();
    }
    else
        return downcast<const sycl::gpu_usm>(mem1).get_buffer() ==
               downcast<const sycl::gpu_usm>(mem2).get_buffer();
}

void* sycl_engine::get_user_context(runtime_types rt_type) const {
    OPENVINO_ASSERT(rt_type == runtime_types::sycl,
        "[GPU] SYCL engine can only provide SYCL context but requested context for ", rt_type);
     auto& sycl_device = downcast<sycl::sycl_device>(*_device);
     return const_cast<void*>(static_cast<const void*>(&sycl_device.get_context()));
}

std::shared_ptr<kernel_builder> sycl_engine::create_kernel_builder() const {
    auto& sycl_device = downcast<sycl::sycl_device>(*_device);
    switch (sycl_device.get_device().get_backend()) {
#ifdef OV_GPU_VENDOR_INTEL
    case ::sycl::backend::opencl:
    case ::sycl::backend::ext_oneapi_level_zero:
        return std::make_shared<sycl::intel::sycl_kernel_builder>(sycl_device);
#endif
#ifdef OV_GPU_VENDOR_NVIDIA
    case ::sycl::backend::ext_oneapi_cuda:
        return std::make_shared<sycl::nvidia::sycl_kernel_builder>(sycl_device);
#endif
    default:
        OPENVINO_THROW("[GPU] No kernel builder available for backend ",
                       sycl_device.get_device().get_backend());
    }
}

bool sycl_engine::extension_supported(::sycl::aspect extension) const {
    auto& sycl_device = get_sycl_device();
    return sycl_device.has(extension);
}

stream::ptr sycl_engine::create_stream(const ExecutionConfig& config) const {
    return std::make_shared<sycl_stream>(*this, config);
}

stream::ptr sycl_engine::create_stream(const ExecutionConfig& config, void* handle) const {
    return std::make_shared<sycl_stream>(*this, config, handle);
}

std::shared_ptr<cldnn::engine> sycl_engine::create(const device::ptr device, runtime_types runtime_type) {
    return std::make_shared<sycl::sycl_engine>(device, runtime_type);
}

std::shared_ptr<cldnn::engine> create_sycl_engine(const device::ptr device, runtime_types runtime_type) {
    return sycl_engine::create(device, runtime_type);
}

}  // namespace sycl
}  // namespace cldnn
