// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "ze_ocl_interop.hpp"

#include <algorithm>
#include <vector>
#include <utility>

namespace cldnn {
namespace ze {
namespace {

constexpr cl_uint CL_L0_CONTEXT_HANDLE = 0x42B0;
constexpr cl_uint CL_L0_IMMEDIATE_CMD_LIST_HANDLE = 0x42B1;
constexpr cl_uint CL_L0_EVENT_HANDLE = 0x42B2;
constexpr cl_uint CL_L0_MEM_OBJ_HANDLE = 0x42B3;
constexpr cl_uint CL_L0_DEVICE_HANDLE = 0x42B4;
constexpr cl_uint CL_L0_PLATFORM_DRIVER_HANDLE = 0x42B5;
constexpr cl_uint CL_L0_IMAGE_HANDLE = 0x42B6;

constexpr cl_mem_properties CL_L0_IMAGE_LIST_END_HANDLE = 0;

inline void expect_success(cl_int error, void *handle, const std::string& message) {
    if (error != CL_SUCCESS || handle == nullptr) {
        OPENVINO_THROW(message,
            " (Error code: ", std::to_string(error),
            ", returned handle=", std::to_string((uintptr_t)handle), ")");
    }
}

bool check_interop_extension(cl_device_id device) {
    size_t size = 0;
    if (clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, 0, nullptr, &size) != CL_SUCCESS || size == 0) {
        return false;
    }
    std::vector<char> extensions(size);
    if (clGetDeviceInfo(device, CL_DEVICE_EXTENSIONS, size, extensions.data(), nullptr) != CL_SUCCESS ||
        extensions.back() != '\0') {
        return false;
    }
    std::istringstream extension_list(extensions.data());
    std::string extension;
    while (extension_list >> extension) {
        if (extension == "cl_intel_level_zero_interop") {
            return true;
        }
    }
    return false;
}

std::vector<cl_device_id> find_ocl_devices() {
    cl_int error;
    cl_uint numPlatforms = 0;
    error = clGetPlatformIDs(0, nullptr, &numPlatforms);
    if (error != CL_SUCCESS || numPlatforms == 0) {
        return {};
    }
    std::vector<cl_platform_id> platform_ids(numPlatforms);
    error = clGetPlatformIDs(numPlatforms, platform_ids.data(), nullptr);
    if (error != CL_SUCCESS) {
        return {};
    }
    std::vector<cl_device_id> device_ids;
    for (auto &platform : platform_ids) {
        cl_uint num_devices = 0;
        error = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 0, nullptr, &num_devices);
        if (error != CL_SUCCESS || num_devices == 0) {
            continue;
        }
        size_t old_size = device_ids.size();
        size_t new_size = old_size + num_devices;
        device_ids.resize(new_size);
        error = clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, num_devices, device_ids.data() + old_size, nullptr);
        if (error != CL_SUCCESS) {
            continue;
        }
    }
    return device_ids;
}

std::vector<std::pair<ze_driver_handle_t, ze_device_handle_t>> find_ze_devices() {
    ze_init_driver_type_desc_t desc = { ZE_STRUCTURE_TYPE_INIT_DRIVER_TYPE_DESC, nullptr, ZE_INIT_DRIVER_TYPE_FLAG_GPU };
    ze_result_t error;
    uint32_t driver_count = 0;
    error = zeInitDrivers(&driver_count, nullptr, &desc);
    if (error != ZE_RESULT_SUCCESS || driver_count == 0) {
        return {};
    }
    std::vector<ze_driver_handle_t> drivers(driver_count);
    error = zeInitDrivers(&driver_count, drivers.data(), &desc);
    if (error != ZE_RESULT_SUCCESS) {
        return {};
    }
    std::vector<std::pair<ze_driver_handle_t, ze_device_handle_t>> all_devices;
    for (auto &driver : drivers) {
        uint32_t device_count = 0;
        error = zeDeviceGet(driver, &device_count, nullptr);
        if (error != ZE_RESULT_SUCCESS || device_count == 0) {
            continue;
        }
        std::vector<ze_device_handle_t> devices(device_count);
        error = zeDeviceGet(driver, &device_count, devices.data());
        if (error != ZE_RESULT_SUCCESS) {
            continue;
        }
        for (auto &device : devices) {
            all_devices.emplace_back(driver, device);
        }
    }
    return all_devices;
}

} // namespace

bool ze_ocl_interop::check_support(ze_device_handle_t ze_device) const {
    auto it = _device_map.find(ze_device);
    return it != _device_map.end() && it->second != nullptr && check_interop_extension(it->second);
};

void ze_ocl_interop::init() {
    // Initialize Level Zero and find devices
    auto ze_devices = find_ze_devices();
    // Initialize OpenCL and find devices
    auto ocl_devices = find_ocl_devices();
    for (auto &ze_device : ze_devices) {
        _device_map[ze_device.second] = nullptr;
    }
    for (auto &ocl_device : ocl_devices) {
        if (!check_interop_extension(ocl_device)) {
            continue;
        }
        ze_device_handle_t ze_dev = nullptr;
        try {
            ze_dev = get_ze_device(ocl_device);
        } catch (...) {
            continue;
        }
        _device_map[ze_dev] = ocl_device;
    }
}

cl_device_id ze_ocl_interop::find_ocl_device(ze_device_handle_t ze_device) const {
    auto it = _device_map.find(ze_device);
    if (it == _device_map.end() || it->second == nullptr) {
        OPENVINO_THROW("[GPU] Failed to find matching OCL device for given ZE device");
    }
    return it->second;
}

ze_driver_handle_t ze_ocl_interop::find_ze_driver(cl_device_id ocl_device) {
    cl_platform_id platform = nullptr;
    cl_int error = clGetDeviceInfo(ocl_device, CL_DEVICE_PLATFORM, sizeof(platform), &platform, nullptr);
    expect_success(error, platform, "[GPU] Failed to get OCL platform for device");
    ze_driver_handle_t driver = nullptr;
    error = clGetPlatformInfo(platform, CL_L0_PLATFORM_DRIVER_HANDLE, sizeof(driver), &driver, nullptr);
    expect_success(error, driver, "[GPU] Attempt to extract ZE driver from OCL platform failed");
    return driver;
}

ze_context_handle_t ze_ocl_interop::get_ze_context(cl_context context) {
    cl_int error;
    ze_context_handle_t ze_context = nullptr;
    error = clGetContextInfo(context, CL_L0_CONTEXT_HANDLE, sizeof(ze_context_handle_t), &ze_context, nullptr);
    expect_success(error, ze_context, "[GPU] Attempt to extract ZE context from OCL context failed");
    return ze_context;
}

ze_command_list_handle_t ze_ocl_interop::get_ze_cmd_list(cl_command_queue queue) {
    cl_int error;
    ze_command_list_handle_t ze_cmd_list;
    error = clGetCommandQueueInfo(queue, CL_L0_IMMEDIATE_CMD_LIST_HANDLE, sizeof(ze_command_list_handle_t), &ze_cmd_list, nullptr);
    expect_success(error, ze_cmd_list, "[GPU] Attempt to extract ZE command list from OCL command queue failed");
    return ze_cmd_list;
}

void* ze_ocl_interop::get_ze_usm(cl_mem ocl_mem) {
    cl_mem mem = ocl_mem;
    cl_int error;
    void *ze_mem;
    error = clGetMemObjectInfo(mem, CL_L0_MEM_OBJ_HANDLE, sizeof(void*), &ze_mem, nullptr);
    expect_success(error, ze_mem, "[GPU] Attempt to extract ZE usm pointer from OCL buffer failed");
    return ze_mem;
}

ze_event_handle_t ze_ocl_interop::get_ze_event(cl_event event) {
    ze_event_handle_t ze_event = nullptr;
    cl_int error = clGetEventInfo(event, CL_L0_EVENT_HANDLE, sizeof(ze_event), &ze_event, nullptr);
    expect_success(error, ze_event, "[GPU] Attempt to extract ZE event from OCL event failed");
    return ze_event;
}

ze_image_handle_t ze_ocl_interop::get_ze_image(cl_mem ocl_mem) {
    auto images = get_ze_images(ocl_mem);
    OPENVINO_ASSERT(images.size() == 1, "[GPU] Expected exactly one ZE image for OCL image, got ", images.size());
    return images.front();
}

ze_image_handle_t ze_ocl_interop::get_ze_image(cl_mem ocl_mem, ze_device_handle_t device) {
    // TODO: Update this function after implementing zeImageGetAllocPropertiesExt in Level Zero API
    const auto images = get_ze_images(ocl_mem);

    cl_context context = nullptr;
    cl_int error = clGetMemObjectInfo(ocl_mem, CL_MEM_CONTEXT, sizeof(context), &context, nullptr);
    expect_success(error, context, "[GPU] Failed to get OCL context from image");

    size_t devices_size = 0;
    error = clGetContextInfo(context, CL_CONTEXT_DEVICES, 0, nullptr, &devices_size);
    OPENVINO_ASSERT(error == CL_SUCCESS && devices_size > 0 && devices_size % sizeof(cl_device_id) == 0,
                    "[GPU] Failed to query OCL context devices (Error code: ", error, ", size: ", devices_size, ")");
    std::vector<cl_device_id> context_devices(devices_size / sizeof(cl_device_id));
    error = clGetContextInfo(context, CL_CONTEXT_DEVICES, devices_size, context_devices.data(), nullptr);
    OPENVINO_ASSERT(error == CL_SUCCESS, "[GPU] Failed to get OCL context devices (Error code: ", error, ")");

    cl_device_id selected_ocl_device = nullptr;
    for (const auto context_device : context_devices) {
        ze_device_handle_t context_ze_device = nullptr;
        error = clGetDeviceInfo(context_device,
                                CL_L0_DEVICE_HANDLE,
                                sizeof(context_ze_device),
                                &context_ze_device,
                                nullptr);
        if (error == CL_SUCCESS && context_ze_device == device) {
            selected_ocl_device = context_device;
            break;
        }
    }
    if (selected_ocl_device == nullptr) {
        selected_ocl_device = ze_ocl_interop::get_instance().find_ocl_device(device);
    }

    const auto get_root_device = [](cl_device_id context_device) {
        cl_device_id parent_device = nullptr;
        const cl_int query_error = clGetDeviceInfo(context_device,
                                                   CL_DEVICE_PARENT_DEVICE,
                                                   sizeof(parent_device),
                                                   &parent_device,
                                                   nullptr);
        OPENVINO_ASSERT(query_error == CL_SUCCESS,
                        "[GPU] Failed to get OCL parent device (Error code: ", query_error, ")");
        return parent_device == nullptr ? context_device : parent_device;
    };

    const auto selected_root = get_root_device(selected_ocl_device);
    std::vector<cl_device_id> root_devices;
    size_t selected_image_index = images.size();
    for (const auto context_device : context_devices) {
        const auto root_device = get_root_device(context_device);
        if (std::find(root_devices.begin(), root_devices.end(), root_device) != root_devices.end()) {
            continue;
        }
        if (root_device == selected_root) {
            selected_image_index = root_devices.size();
        }
        root_devices.push_back(root_device);
    }

    OPENVINO_ASSERT(images.size() == root_devices.size(),
                    "[GPU] OCL image has ", images.size(), " ZE handles for ", root_devices.size(),
                    " root devices in its context");
    OPENVINO_ASSERT(selected_image_index < images.size(),
                    "[GPU] Selected ZE device is not present in the OCL image context");
    return images[selected_image_index];
}

std::vector<ze_image_handle_t> ze_ocl_interop::get_ze_images(cl_mem ocl_mem) {
    size_t size = 0;
    cl_int error = clGetImageInfo(ocl_mem, CL_L0_IMAGE_HANDLE, 0, nullptr, &size);
    OPENVINO_ASSERT(error == CL_SUCCESS && size > 0 && size % sizeof(ze_image_handle_t) == 0,
                    "[GPU] Failed to query ZE image handles from OCL image (Error code: ", error, ", size: ", size, ")");
    std::vector<ze_image_handle_t> images(size / sizeof(ze_image_handle_t), nullptr);
    error = clGetImageInfo(ocl_mem, CL_L0_IMAGE_HANDLE, size, images.data(), nullptr);
    for (auto image : images) {
        expect_success(error, image, "[GPU] Attempt to extract ZE image from OCL image failed");
    }
    return images;
}

ze_device_handle_t ze_ocl_interop::get_ze_device(cl_device_id device) {
    ze_device_handle_t ze_device = nullptr;
    cl_int error = clGetDeviceInfo(device, CL_L0_DEVICE_HANDLE, sizeof(ze_device_handle_t), &ze_device, nullptr);
    expect_success(error, ze_device, "[GPU] Attempt to extract ZE device from OCL device failed");
    return ze_device;
}

cl_context ze_ocl_interop::create_cl_context(ze_context_handle_t context, const ocl_context_args& args) {
    cl_context_properties properties[] = {CL_L0_CONTEXT_HANDLE, reinterpret_cast<cl_context_properties>(context), 0};
    constexpr cl_uint num_devices = 1;
    cl_int error;
    auto* converted_context = clCreateContext(properties, num_devices, &args.device, nullptr, nullptr, &error);
    expect_success(error, converted_context, "[GPU] Attempt to create CL context from ZE context failed");
    return converted_context;
}

cl_command_queue ze_ocl_interop::create_cl_queue(ze_command_list_handle_t cmd_list, const ocl_queue_args& args) {
    // Works only for immediate command lists
    cl_queue_properties properties[] = {CL_L0_IMMEDIATE_CMD_LIST_HANDLE, reinterpret_cast<cl_queue_properties>(cmd_list), 0};
    cl_int error;
    auto* converted_queue = clCreateCommandQueueWithProperties(args.context, args.device, properties, &error);
    expect_success(error, converted_queue, "[GPU] Attempt to create CL command queue from ZE command list failed");
    return converted_queue;
}

cl_mem ze_ocl_interop::create_cl_buffer(void* usm_ptr, const ocl_buffer_args& args) {
    cl_mem_properties properties[] = {CL_L0_MEM_OBJ_HANDLE, reinterpret_cast<cl_mem_properties>(usm_ptr), 0};
    cl_int error;
    cl_mem converted_mem = clCreateBufferWithProperties(args.context, properties, args.flags, args.size, nullptr, &error);
    expect_success(error, converted_mem, "[GPU] Attempt to create CL buffer from ZE USM failed");
    return converted_mem;
}

cl_mem ze_ocl_interop::create_cl_image(ze_image_handle_t image, const ocl_image_args& args) {
    cl_mem_properties properties[] = {CL_L0_IMAGE_HANDLE, reinterpret_cast<cl_mem_properties>(image), 0, 0};
    cl_int error;
    cl_mem converted_mem = clCreateImageWithProperties(args.context, properties, args.flags, &args.format, &args.desc, nullptr, &error);
    expect_success(error, converted_mem, "[GPU] Attempt to create CL image from ZE image failed");
    return converted_mem;
}

cl_mem ze_ocl_interop::create_cl_image(const std::vector<ze_image_handle_t>& images, const ocl_image_args& args) {
    // creating CL image from multiple ZE images
    OPENVINO_ASSERT(!images.empty(), "[GPU] At least one ZE image is required to create an OCL image");
    std::vector<cl_mem_properties> properties{CL_L0_IMAGE_HANDLE};
    for (auto image : images) {
        OPENVINO_ASSERT(image != nullptr, "[GPU] Cannot create an OCL image from a null ZE image");
        properties.push_back(reinterpret_cast<cl_mem_properties>(image));
    }
    properties.push_back(CL_L0_IMAGE_LIST_END_HANDLE);
    properties.push_back(0);
    cl_int error;
    cl_mem converted_mem = clCreateImageWithProperties(args.context, properties.data(), args.flags, &args.format, &args.desc, nullptr, &error);
    expect_success(error, converted_mem, "[GPU] Attempt to create CL image from ZE image failed");
    return converted_mem;
}


}  // namespace ze
}  // namespace cldnn
