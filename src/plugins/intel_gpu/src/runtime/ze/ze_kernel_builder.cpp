// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ze_kernel_builder.hpp"

// To be removed once OCL compilation is no longer required
#include "ocl/ocl_kernel_builder.hpp"
#include "ocl/ocl_device_detector.hpp"

#include <map>

using namespace cldnn;
using namespace ze;

std::shared_ptr<ocl::ocl_device> ze_kernel_builder::find_ocl_device() const {
    using namespace cldnn::ocl;
    auto devices = ocl_device_detector::get_available_devices(nullptr, nullptr);
    const auto &dev_info = m_device.get_info();
    for (const auto& [key, dev] : devices) {
        auto ocl_dev = std::dynamic_pointer_cast<ocl_device>(dev);
        OPENVINO_ASSERT(ocl_dev != nullptr, "[GPU] Unexepected null device");
        if (ocl_dev->get_info().uuid.uuid == dev_info.uuid.uuid) {
            return ocl_dev;
        }
    }
    return nullptr;
}

void ze_kernel_builder::init_ocl_builder() const {
    m_ocl_device = find_ocl_device();
    OPENVINO_ASSERT(m_ocl_device != nullptr, "[GPU] Level Zero kernel builder was not able to find matching OCL device");
    if (!m_ocl_device->is_initialized()) {
        m_ocl_device->initialize();
    }
    m_ocl_builder = std::make_shared<ocl::ocl_kernel_builder>(*m_ocl_device);
}

void ze_kernel_builder::query_compiler_info(device_info& info) const {
    const auto selected = get_compiler();
    if (selected != compiler::ocl) {
        info.supports_opencl_c_2_0 = selected == compiler::ze_cl20;
        return;
    }
    try {
        if (const auto device = find_ocl_device()) {
            const auto& ocl_info = device->get_info();
            info.supports_opencl_c_2_0 = ocl_info.supports_opencl_c_2_0;
            info.supports_work_group_collective_functions = ocl_info.supports_work_group_collective_functions;
            info.platform_vendor = ocl_info.platform_vendor;
        }
    } catch (const std::exception& e) {
        GPU_DEBUG_INFO << "[GPU] OpenCL compiler lookup failed: " << e.what() << std::endl;
    }
}

ze_kernel_builder::compiler ze_kernel_builder::get_compiler() const {
    static std::map<ze_device_handle_t, compiler> cache;
    static std::mutex m;
    // Prevent multiple threads from checking support at the same time
    std::lock_guard lock(m);
    auto* dev_handle = m_device.get_device().handle();
    if (cache.find(dev_handle) != cache.end()) {
        return cache.at(dev_handle);
    }
    try {
        std::vector<kernel::ptr> out;
        build_kernels_ze(cl20_probe, sizeof(cl20_probe) - 1, KernelFormat::SOURCE, "-cl-std=CL2.0", out);
        cache[dev_handle] = compiler::ze_cl20;
    } catch (const std::exception&) {
        // A compiler without collectives can still build the OpenCL C 1.2 kernels natively.
        try {
            constexpr char src[] = "__kernel void k(){}";
            std::vector<kernel::ptr> out;
            build_kernels_ze(src, sizeof(src) - 1, KernelFormat::SOURCE, "", out);
            cache[dev_handle] = compiler::ze;
        } catch (const std::exception&) {
            GPU_DEBUG_INFO << "[GPU] Device(" << dev_handle << ") does not support kernel compilation from source through Level Zero" << std::endl;
            cache[dev_handle] = compiler::ocl;
        }
    }
    return cache.at(dev_handle);
}

void ze_kernel_builder::build_kernels_ze(const void *src, size_t src_bytes, KernelFormat src_format, const std::string &options, std::vector<kernel::ptr> &out) const {
    ze_module_desc_t module_desc = {
            ZE_STRUCTURE_TYPE_MODULE_DESC,
            nullptr,
            ZE_MODULE_FORMAT_NATIVE,
            src_bytes,
            reinterpret_cast<const uint8_t *>(src),
            options.c_str(),
            nullptr // specialization constants
        };
    switch (src_format) {
        case KernelFormat::SOURCE: {
            // Account for NULL terminator in source format
            module_desc.inputSize += 1;
            module_desc.format = ze_module_format_oclc;
            break;
        }
        case KernelFormat::NATIVE_BIN: {
            module_desc.format = ZE_MODULE_FORMAT_NATIVE;
            break;
        }
        default:
            OPENVINO_THROW("[GPU] Trying to build kernel from unexpected format");
            break;
    }
    ze_module_handle_t module_handle;
    ze_module_build_log_handle_t log_handle;
    auto* ctx_handle = m_device.get_context().handle();
    auto* device_handle = m_device.get_device().handle();
    ze_result_t build_result = ze::zeModuleCreate(ctx_handle, device_handle, &module_desc, &module_handle, &log_handle);
    ze_module_build_log_resource build_log_holder(log_handle);
    if (build_result != ZE_RESULT_SUCCESS) {
        size_t log_size = 0;
        OV_ZE_EXPECT(ze::zeModuleBuildLogGetString(log_handle, &log_size, nullptr));
        std::string log(log_size, ' ');
        OV_ZE_EXPECT(ze::zeModuleBuildLogGetString(log_handle, &log_size, log.data()));
        GPU_DEBUG_INFO << "-------- Kernel build error" << std::endl;
        GPU_DEBUG_INFO << log << std::endl;
        GPU_DEBUG_INFO << "-------- End of Kernel build error" << std::endl;
        OPENVINO_THROW("[GPU] Failed to build module");
    }
    ze_module_resource module_holder(module_handle);
    ze_kernel::create_kernels_from_module(module_holder, build_log_holder, out);
}

void ze_kernel_builder::build_kernels_ocl(const void *src, size_t src_bytes, KernelFormat src_format, const std::string &options, std::vector<kernel::ptr> &out) const {
    OPENVINO_ASSERT(src_format == KernelFormat::SOURCE, "[GPU] Level Zero kernel builder should only fallback to OCL when building kernels from source");
    OPENVINO_ASSERT(m_ocl_builder != nullptr, "[GPU] Level Zero kernel builder expected initialized OCL builder");
    std::vector<kernel::ptr> tmp;
    m_ocl_builder->build_kernels(src, src_bytes, src_format, options, tmp);
    OPENVINO_ASSERT(!tmp.empty(), "[GPU] Level Zero kernel builder expected non-empty module");
    auto binary = tmp[0]->get_binary();

    build_kernels_ze(binary.data(), binary.size(), KernelFormat::NATIVE_BIN, options, out);
}

void ze_kernel_builder::build_kernels(const void *src, size_t src_bytes, KernelFormat src_format, const std::string &options, std::vector<kernel::ptr> &out) const {
    if (src_format == KernelFormat::SOURCE && get_compiler() == compiler::ocl) {
        {
            std::lock_guard lock(this->m_mutex);
            // Prevent ocl builder init call from multiple threads
            if (!m_ocl_builder) {
                init_ocl_builder();
            }
        }
        build_kernels_ocl(src, src_bytes, src_format, options, out);
    } else {
        build_kernels_ze(src, src_bytes, src_format, options, out);
    }
}
